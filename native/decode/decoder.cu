#include "decoder.h"
#include "attention.h"
#include "keys.cuh"
#include "moe.h"
#include "residual.h"
#include "../head/inkhead.h"
#include "../inktrace.h"
#include "../sampler/lanes.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
using Byte = unsigned char;
constexpr size_t H = 2304, V = INK_HEAD_VOCAB, Row = H*2, Payload = 3*Row+4*V;
constexpr size_t Debug = 338*Row, MiB = 1<<20, Post = 256<<10;
constexpr size_t RouteSize = 576, Routes = 48*RouteSize;
// Three prior BF16 rows for each residual convolution, plus K/V history.
constexpr size_t History = 3*Row, KVHistory = 6*1024*2, Saved = 2*History+KVHistory;
static_assert(48*Saved <= 2*MiB);
constexpr unsigned Depth = 3;
thread_local std::string failure;

void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
void gpu(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void ring_ok(int status) { if (status != INK_OK) throw std::runtime_error(ink_error(status)); }
size_t align_up(size_t n) { return (n+255) & ~size_t(255); }
constexpr int logical(int visit) {
    return visit < 6 ? visit : visit < 42 ? 6+(visit-6)%12 : visit-24;
}
static_assert(logical(41)==17 && logical(47)==23);

struct Input { int token, position, pass; };
// Runs after the previous publication on the same stream. Kernel arguments
// are copied at launch, so no asynchronous host staging buffer is needed.
__global__ void next_input(Input *in, int token, int position, const uint32_t *id,
                           const uint32_t *output_ids=nullptr) {
    if(token == -1) {
        if constexpr (V == INK_HEAD_INPUT_VOCAB) in->token = static_cast<int>(*id);
        else in->token = static_cast<int>(output_ids[*id]);
        ++in->position;
    } else {
        in->token = token;
        in->position = position;
    }
    in->pass = 0;
}
__global__ void stamp(uint64_t *slot) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *slot=t;
}
__global__ void intervene(const Input *in, int pass, __nv_bfloat16 *x, const float *delta) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    if (in->pass == pass && i < H) x[i]=__float2bfloat16(__bfloat162float(x[i])+delta[i]);
}

// Copy only live rows. A reset has no live KV, just zeroed convolution
// histories. No kernel reads a slot until prepare() has written it.
struct CacheLayout {
    size_t offset[48];
    int rows[48];
};

// A speculative forward changes the histories of all visits and may
// replace one live sliding KV row plus its compact key tags. Full KV is
// append-only. Its uncommitted suffix lies beyond the logical position.
constexpr size_t KVRowBytes=KVHistory/6, UndoStride=Saved+2*KVRowBytes+16;
struct LaneState { Byte *cache[4]; int pos[4]; };

template<bool Restore>
__global__ void lane_undo(CacheLayout layout, LaneState lanes, Byte *storage, int mask, bool compact) {
    int slot=blockIdx.z, visit=blockIdx.y;
    if(!(mask & (1<<slot))) return;
    auto base=lanes.cache[slot]+layout.offset[visit];
    auto saved=storage+(slot*48+visit)*UndoStride;
    int rows=layout.rows[visit], pos=lanes.pos[slot];
    bool wrap=pos>=rows;
    int row=pos%rows;
    size_t i=(blockIdx.x*blockDim.x+threadIdx.x)*16;
    if(i==0 && wrap && compact) {
        static_assert(ink_keys::Heads==sizeof(uint64_t));
        auto tags=ink_keys::tags(reinterpret_cast<ink_keys::B*>(base+Post),rows);
        auto tag=reinterpret_cast<uint64_t*>(tags)+row;
        auto backup=reinterpret_cast<uint64_t*>(saved+Saved+2*KVRowBytes);
        if constexpr (Restore) *tag=*backup;
        else *backup=*tag;
    }
    if(i>=Saved+(wrap ? 2*KVRowBytes : 0)) return;
    size_t offset=i;
    if(i>=2*History) offset+=Post-2*History;
    if(i>=Saved) offset+=(row+(i>=Saved+KVRowBytes ? rows-1 : 0))*KVRowBytes;
    auto data=reinterpret_cast<uint4*>(base+offset);
    auto backup=reinterpret_cast<uint4*>(saved+i);
    if constexpr (Restore) *data=*backup;
    else *backup=*data;
}

__global__ void lane_feedback(int *tokens, int n, const ink_choice *choices, const uint32_t *ids) {
    int i=threadIdx.x;
    int index=choices[i].token;
    if constexpr (V==INK_HEAD_INPUT_VOCAB) tokens[i]=index;
    else tokens[i]=int(ids[index]);
    ++tokens[n+i];
}

__global__ void transfer_cache(CacheLayout layout, Byte *dst, const Byte *src,
                               const Byte *before_last, int length, int compact=0) {
    constexpr int KVRow=KVHistory/6;
    const unsigned v=blockIdx.y;
    const size_t start=layout.offset[v];
    const int rows=layout.rows[v];
    // Within a lane full-attention KV below the checkpoint is append-only.
    // Keep convolution histories and only the sliding rings which can wrap.
    const int live=compact && v%6==5 ? 0 : min(length,rows);
    const size_t bytes=Saved+2*live*KVRow;
    for(size_t i=(blockIdx.x*blockDim.x+threadIdx.x)*16; i<bytes;
        i+=gridDim.x*blockDim.x*16) {
        size_t offset=start+i;
        if(i>=2*History) offset+=Post-2*History;
        if(i>=Saved+live*KVRow) offset+=size_t(rows-live)*KVRow;
        // Full visits save only histories. There are v-v/6 sliding
        // visits before v, including at the 5 -> 6 boundary.
        size_t stored=v*Saved+(v-v/6)*2*1024*KVRow+i;
        auto p=reinterpret_cast<uint4*>(dst+(compact==1 ? stored : offset));
        if(before_last && i<Saved)
            *p=*reinterpret_cast<const uint4*>(before_last+v*Saved+i);
        else if(src)
            *p=*reinterpret_cast<const uint4*>(src+(compact==2 ? stored : offset));
        else
            *p=make_uint4(0,0,0,0);
    }
}

// A checkpoint and the prompt kernels use ordinary BF16. Recode only at
// mode transitions, never scan the prompt once per generated token.
static_assert(2*History + ink_keys::Heads*ink_keys::MaxRows <= Post);
static_assert(KVHistory == 6 * ink_keys::Heads * ink_keys::Width * sizeof(ink_keys::B));
__global__ void convert_keys(CacheLayout layout, Byte* cache, int length, bool unpack) {
    using namespace ink_keys;
    const int visit=blockIdx.y, rows=layout.rows[visit];
    auto history=reinterpret_cast<B*>(cache+layout.offset[visit]+Post);
    const int lane=threadIdx.x%32;
    for (int row=blockIdx.x;row<min(rows,length);row+=gridDim.x) {
        int head=row*Heads+threadIdx.x/32;
        auto data=history+KVHistory/sizeof(B)+head*Width;
        auto tag=tags(history,rows)+head;
        B x[4];
        // Each warp reads and overwrites the same head in a different order.
        if (unpack) {
            get_head(data,tag,lane,x);
            __syncwarp();
            #pragma unroll
            for (int j=0;j<4;j++) data[lane+j*32]=x[j];
        } else {
            #pragma unroll
            for (int j=0;j<4;j++) x[j]=data[lane+j*32];
            __syncwarp();
            put_head(data,tag,lane,x);
        }
    }
}

struct Memory {
    Byte *p{};
    void reserve(size_t bytes) { gpu(cudaMalloc(&p, bytes)); }
    ~Memory() { if(p) cudaFree(p); }
};
} // namespace

struct ink_decoder {
    bool fp32_head=false;
    std::unordered_map<std::string,void*> weights;
    Memory model, arena, cache, prefix, packed_head, packed_attn, prompt;
    Memory second_cache, wide;
    // An async copy may still read its pageable source after returning.
    // Keep sources here, even if a launch throws, and wait for the stream
    // before reusing one.
    int prompt_input[2*InkWideRows], lane_input[8];
    Input step_input[2];
    cublasHandle_t blas{};
    Memory blas_workspace;
    int max_window=InkPromptRows;
    bool mma_experts=false, mma_attention=false, nvfp4=false, row_major=false;
    static constexpr size_t WideHeader=2*InkWideRows*sizeof(int);
    static constexpr size_t WideStates=16*InkWideRows*Row;
    static constexpr size_t WideResidual=InkWideRows*(128u<<10);
    int lane_pos[4]{}, lane_saved[2][4]{};
    int lanes=0;
    bool compact=false, encoded[4]{}, partial_tiles=false, linear_continuations=false;
    Memory scale_cache;
    Byte* exceptions=nullptr;
    size_t head_bytes=0;
    Memory more_cache[2], lane_prefix[2][4], batch_output;
    Memory lane_backup;
    int ahead=0, sampled=0;
    uint64_t launches=0, reused=0, cancelled=0;
    ink_lane expected[4]{};
    std::vector<uint32_t> output_ids;
    Memory device_ids;
    // Bind the output map before loading, packing or capturing any graphs.
    void restrict_head(const uint32_t *ids, size_t count) {
        require(ids && count==V, "invalid output map length");
        for(size_t i=0;i<count;++i)
            require(ids[i]<INK_HEAD_INPUT_VOCAB && (!i || ids[i]>ids[i-1]),"unordered output IDs");
        output_ids.assign(ids,ids+count);
        device_ids.reserve(V*sizeof(uint32_t));
        gpu(cudaMemcpy(device_ids.p,ids,V*sizeof(uint32_t),cudaMemcpyHostToDevice));
    }
    Byte* lane_cache(int slot) {
        return slot==0 ? cache.p : slot==1 ? second_cache.p : more_cache[slot-2].p;
    }
    int saved=-1, tap_count=0;
    CacheLayout layout{};
    cudaStream_t st{};
    // [0,1] single, [2,3] consecutive pair, [5,6] second slot alone,
    // [7,8] independent slots, [10] second slot consecutive pair.
    // Lazily capture at most one prompt graph per exact length and lane.
    static constexpr int PromptGraph = 11;
    static constexpr int WideGraph=PromptGraph+2*InkPromptRows;
    static constexpr int FreshGraph=WideGraph+InkWideRows/InkPromptRows-1;
    static constexpr int AlignedGraph=FreshGraph+InkWideRows/InkPromptRows-1;
    static constexpr int LaneGraph=AlignedGraph+InkWideRows/64-1;
    cudaGraphExec_t graphs[LaneGraph+16]{};
    ink_ring *ring{};
    cudaEvent_t ready[Depth]{};
    // Counters track the transport's lifetime sequence, including serial
    // predictions. Never rewind them when the KV cache is reset.
    uint64_t submitted{}, consumed{}, last_request{}, last_step{};
    bool chain=false;
    Input *in{};
    float *delta{};
    Byte *states{}, *reference{};
    Byte *undo{};
    float *scores2{};
    uint32_t *id{};
    uint64_t *timer{};
    float *scores{};
    size_t cache_bytes{};
    int cap{}, pos{}, edit{};
    bool failed=false, has_embedding=false;

    ~ink_decoder() {
        if(st) abort_work();
        for(auto e: ready) if(e) cudaEventDestroy(e);
        for(auto g: graphs) if(g) cudaGraphExecDestroy(g);
        if(ring) ink_destroy(ring);
        if(blas) cublasDestroy(blas);
        if(st) cudaStreamDestroy(st);
    }

    void load(int fd, const ink_tensor *table, size_t n) {
        require(fd>=0 && table && n==822, "expected pinned Inkling-2-Mini text tensors");
        struct stat meta{};
        require(!fstat(fd,&meta) && S_ISREG(meta.st_mode) && meta.st_size>0,"invalid model file");
        size_t need=0;
        for(size_t i=0;i<n;++i) {
            const auto& t=table[i];
            require(t.key && t.bytes && t.bytes <= 1024*MiB && t.offset < 24*1024*MiB, "invalid shard entry");
            require(t.offset+t.bytes<=size_t(meta.st_size),"short weight file");
            if(!strcmp(t.key,"model.llm.unembed.weight")) head_bytes=t.bytes;
            need+=align_up(t.bytes);
        }
        require(need < 22*1024*MiB, "invalid text size");
        model.reserve(need);
        // A fixed staging buffer bounds resident file-backed pages during loading.
        std::vector<Byte> staging(16*MiB);
        auto dst=model.p;
        for(size_t i=0;i<n;++i) {
            const auto& t=table[i];
            require(weights.emplace(t.key,dst).second, "duplicate tensor");
            // Keep the original allocation for compact expert-scale reuse.
            // Only the output matrix is filtered. Gather whole rows in the
            // bounded host staging buffer, preserving ascending token ID.
            const bool reduce=V!=INK_HEAD_INPUT_VOCAB && !strcmp(t.key,"model.llm.unembed.weight");
            if(reduce) require(t.bytes>=INK_HEAD_INPUT_VOCAB*Row && !(t.bytes%Row),"short output matrix");
            const size_t batch=reduce ? (staging.size()/Row)*Row : staging.size();
            size_t next=0;
            for(size_t j=0;j<t.bytes;) {
                size_t count=std::min<size_t>(batch,t.bytes-j);
                auto got=pread(fd, staging.data(), count, t.offset+j);
                if(got<0 && errno==EINTR) continue;
                require(got>0,"incomplete checkpoint");
                if(reduce) {
                    for(size_t read=got;read<count;) {
                        auto more=pread(fd,staging.data()+read,count-read,t.offset+j+read);
                        if(more<0 && errno==EINTR) continue;
                        require(more>0,"incomplete output matrix");
                        read+=more;
                    }
                    size_t first=next;
                    while(next<V && output_ids[next]*Row<j+count) {
                        std::memmove(staging.data()+(next-first)*Row,
                                     staging.data()+(output_ids[next]*Row-j),Row);
                        ++next;
                    }
                    if(next>first) gpu(cudaMemcpy(dst+first*Row,staging.data(),(next-first)*Row,cudaMemcpyHostToDevice));
                    j+=count;
                } else {
                    gpu(cudaMemcpy(dst+j,staging.data(),got,cudaMemcpyHostToDevice));
                    j+=got;
                }
            }
            require(!reduce || next==V,"missing output rows");
            dst+=align_up(t.bytes);
        }
        // Pageable uploads can return before the last DMA completes. The
        // nonblocking inference stream will not implicitly wait on stream 0.
        gpu(cudaStreamSynchronize(nullptr));
    }

    template<class F> void capture(int index, F emit) {
        cudaGraph_t graph{};
        gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        try { emit(); }
        catch (...) {
            cudaStreamEndCapture(st,&graph);
            if(graph) cudaGraphDestroy(graph);
            throw;
        }
        gpu(cudaStreamEndCapture(st,&graph));
        auto status=cudaGraphInstantiate(&graphs[index],graph,0);
        cudaGraphDestroy(graph);
        gpu(status);
    }

    void init(int capacity, int options) {
        require(capacity>0 && capacity<=InkMaxCapacity,"invalid capacity");
        cap=capacity;
        fp32_head=options & 128;
        mma_experts=options & 256;
        mma_attention=options & 512;
        nvfp4=options & 8192;
        row_major=options & 16384;
        compact=options & 32768;
        require(!compact || (row_major && cap<=ink_keys::MaxRows),"compact decode needs row-major experts and capacity <= 16384");
        require(!row_major || nvfp4,"row-major option requires NVFP4");
        require(!nvfp4 || (mma_experts && ink_has_nvfp4()),"NVFP4 prefill unavailable");
        if(mma_experts) max_window=InkWideRows >> ((options>>10)&7);
        partial_tiles=options & 65536;
        require(!partial_tiles || (nvfp4 && mma_attention && max_window>InkPromptRows),
                "partial tiles need wide NVFP4 prefill and tensor attention");
        linear_continuations=options & 131072;
        require(!linear_continuations || (partial_tiles && max_window>=256),
                "linear continuations need partial tiles and a window of at least 256");
        require(max_window>=InkPromptRows, "invalid prefill window");
        gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        if(mma_attention && mma_experts && max_window>InkPromptRows) {
            // Provide one workspace for the serialized stream. Graph
            // captures otherwise may retain a separate allocation each.
            blas_workspace.reserve(8*MiB);
            require(cublasCreate(&blas)==CUBLAS_STATUS_SUCCESS &&
                    cublasSetStream(blas,st)==CUBLAS_STATUS_SUCCESS &&
                    cublasSetMathMode(blas,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)==CUBLAS_STATUS_SUCCESS &&
                    cublasSetWorkspace(blas,blas_workspace.p,8*MiB)==CUBLAS_STATUS_SUCCESS,
                    "cuBLAS setup failed");
        }
        arena.reserve(26*MiB);
        in=reinterpret_cast<Input*>(arena.p);
        delta=reinterpret_cast<float*>(arena.p+256);
        states=arena.p+13*MiB;
        reference=states+Debug;
        // Retain the score addresses and alignment of earlier captures.
        scores=reinterpret_cast<float*>(reference+Debug+3*Row);
        id=reinterpret_cast<uint32_t*>(scores+V);
        undo=arena.p+22*MiB;
        scores2=reinterpret_cast<float*>(arena.p+24*MiB+3*Row);
        require(reinterpret_cast<Byte*>(id+2)<=arena.p+18*MiB &&
                reinterpret_cast<Byte*>(scores2+V)<=arena.p+26*MiB,"workspace overflow");
        for(int i=0;i<48;i++) {
            layout.offset[i]=cache_bytes;
            const size_t bytes=ink_attention_bytes(cap,logical(i));
            layout.rows[i]=(bytes-KVHistory)/(2*(KVHistory/6));
            cache_bytes+=Post+align_up(bytes);
        }
        cache.reserve(cache_bytes);
        ring_ok(ink_create(&ring,4,V));
        for(auto& e: ready)
            gpu(cudaEventCreateWithFlags(&e,cudaEventDisableTiming | cudaEventBlockingSync));
        if(options & 2) timer=reinterpret_cast<uint64_t*>(arena.p+65536);
        if(options & 4) {
            ink_prepare_hf_scales(weights,st);
            gpu(cudaStreamSynchronize(st));
        }
        if(nvfp4 && !row_major) {
            ink_pack_nvfp4(weights,st);
            gpu(cudaGetLastError());
            gpu(cudaStreamSynchronize(st));
        }
        if(options & 8) {
            packed_head.reserve(ink_head_pack_bytes());
            require(ink_head_pack(weights.at("model.llm.unembed.weight"),packed_head.p,st)==0,
                    "output weight packing failed");
            gpu(cudaStreamSynchronize(st));
        }
        if(options & 16) {
            packed_attn.reserve(ink_attention_pack_bytes());
            ink_prepare_attention(weights,packed_attn.p,st);
            gpu(cudaStreamSynchronize(st));
        }
        if(options & 1) {
            // Single or paired positions, with or without the output head.
            for(int t=0;t<(cap>=2 ? 4 : 2);t++) {
                capture(t,[&] { forward(t&1,false,nullptr,t>=2); });
            }
        }
        reset();
    }

    void transfer(Byte *dst,const Byte *src=nullptr,int length=0,const Byte *history=nullptr) {
        // Limit empty blocks when the sliding layers have filled their rings.
        dim3 grid(std::min(256,10+length),48);
        transfer_cache<<<grid,256,0,st>>>(layout,dst,src,history,length);
        gpu(cudaGetLastError());
    }

    // Once lane mode starts no serial graph can run again. Packed head
    // tiles never need their raw copies. Move just the exceptions behind
    // the scale array, then reuse the old raw matrix for both buffers.
    void prepare_compact() {
        auto raw=static_cast<Byte*>(weights.at("model.llm.unembed.weight"));
        const size_t bytes=ink_scale_bytes();
        // The checkpoint pads the vocabulary beyond the 200058 scored rows.
        require(head_bytes>=V*Row && head_bytes>bytes && !(bytes%256),"wrong vocabulary allocation");
        Memory staging;
        if (packed_head.p) {
            staging.reserve(head_bytes-bytes);
            unsigned count=0;
            require(ink_head_exceptions(packed_head.p,raw,staging.p,head_bytes-bytes,id,&count,st)==0,
                    "failed to index vocabulary exceptions");
            size_t live=size_t(count)*512;
            if (live<=head_bytes-bytes) {
                exceptions=raw+bytes;
                if (live) gpu(cudaMemcpyAsync(exceptions,staging.p,live,cudaMemcpyDeviceToDevice,st));
                ink_scales(weights,raw,st);
                gpu(cudaGetLastError());
                gpu(cudaStreamSynchronize(st));
                return;
            }
        }
        // Unpacked heads and unusual checkpoints retain the full matrix.
        scale_cache.reserve(bytes);
        ink_scales(weights,scale_cache.p,st);
        gpu(cudaGetLastError());
    }

    void enable_lanes(int width=2) {
        require(!lanes && !failed && !chain && !edit && !has_embedding && !pos &&
                saved < 0 && submitted==consumed, "lanes require an idle reset decoder without snapshots");
        require(!compact || width==4,"compact decode requires four lanes");
        second_cache.reserve(cache_bytes);
        if(width==4) {
            for(auto& mem : more_cache) mem.reserve(cache_bytes);
            batch_output.reserve(4*Payload+4*Row+256);
            if (compact) {
                // A failed conversion may already have overwritten raw weights.
                failed=true;
                prepare_compact();
            }
            if(!prompt.p) prompt.reserve(4*MiB+256);
        }
        for(int i=1;i<width;++i) transfer(lane_cache(i));
        gpu(cudaStreamSynchronize(st));
        lanes=width;
        failed=false;
    }

    void key_format(int slot, bool pack) {
        if (encoded[slot]==pack) return;
        if (lane_pos[slot]) {
            convert_keys<<<dim3(std::min(lane_pos[slot],1024),48),ink_keys::Heads*32,0,st>>>(
                layout,lane_cache(slot),lane_pos[slot],!pack);
            gpu(cudaGetLastError());
        }
        encoded[slot]=pack;
    }

    void reset_lane(int slot) {
        require(!failed && slot>=0 && slot<lanes, "invalid lane reset");
        cancel_ahead();
        transfer(lane_cache(slot));
        gpu(cudaStreamSynchronize(st));
        encoded[slot]=false;
        lane_pos[slot]=lane_saved[0][slot]=lane_saved[1][slot]=0;
    }

    void lane_snapshot(int slot,bool save,int bank=0) {
        require(!failed && slot>=0 && slot<lanes, "invalid snapshot slot");
        cancel_ahead();
        auto& saved_cache=lane_prefix[bank][slot];
        auto& length=lane_saved[bank][slot];
        if(save) {
            require(lane_pos[slot]>0 && lane_pos[slot]<cap,"invalid snapshot length");
            if(!saved_cache.p) saved_cache.reserve(48*Saved+40*2*1024*(KVHistory/6));
            length=lane_pos[slot];
        } else {
            require(length>0,"no saved prefix");
            lane_pos[slot]=length;
            // Appending to this prefix can overwrite the full-attention
            // rows required by any later checkpoint on this slot.
            auto& other=lane_saved[1-bank][slot];
            if(other>length) other=0;
        }
        // A restore needs only the append-only full-attention prefix.
        // Sliding rows are overwritten immediately by the saved BF16 ring.
        key_format(slot,false);
        auto live=lane_cache(slot);
        transfer_cache<<<dim3(256,48),256,0,st>>>(layout,save?saved_cache.p:live,
                save?live:saved_cache.p,nullptr,lane_pos[slot],save?1:2);
        gpu(cudaGetLastError());
        gpu(cudaStreamSynchronize(st));
    }

    void lane_step(ink_lane *slots) {
        require(lanes==2 && !failed && slots && submitted==consumed, "lanes unavailable");
        int mask=0, count=0;
        bool predict=false;
        for(int i=0;i<2;++i) {
            auto& item=slots[i];
            if(item.token==-1 && !item.record) continue;
            require(item.token>=0 && item.token<int(INK_HEAD_INPUT_VOCAB) && lane_pos[i]<cap, "invalid lane input");
            mask|=1<<i;
            step_input[count++]={item.token,lane_pos[i],0};
            predict |= item.record!=nullptr;
        }
        require(count && (!slots[0].record || slots[0].record!=slots[1].record),
                "empty batch or aliased outputs");
        const int g=(mask==1 ? 0 : mask==2 ? 5 : 7)+int(predict);
        if(graphs[0] && !graphs[g])
            capture(g,[&] { forward(predict,false,nullptr,count==2,mask); });
        gpu(cudaMemcpyAsync(in,step_input,count*sizeof(Input),cudaMemcpyHostToDevice,st));
        if(graphs[g]) gpu(cudaGraphLaunch(graphs[g],st));
        else forward(predict,false,nullptr,count==2,mask);
        // When slot one runs alone its data is in the first workspace.
        // Keep publication and read order identical for mixed prompt steps.
        for(int i=0;i<2;++i) {
            auto& item=slots[i];
            if(item.record) publish(item.request,item.step,count==2 && i==1);
        }
        gpu(cudaStreamSynchronize(st));
        for(int i=0;i<2;++i) {
            auto& item=slots[i];
            if(item.record) receive(item.request,item.step,item.record,&item.selected);
            if(mask & (1<<i)) ++lane_pos[i];
        }
    }

    void reset() {
        require(!failed && !lanes, "cannot reset failed or lane decoder");
        if(chain) discard();
        // Attention addresses only positions <= pos. Unwritten KV tails
        // never participate. Clear histories for all independent visits.
        transfer(cache.p);
        gpu(cudaStreamSynchronize(st));
        pos=edit=tap_count=0;
        has_embedding=false;
    }

    void checkpoint(bool save) {
        require(!lanes && !failed && !chain && !edit && !has_embedding, "finish the request before checkpointing");
        if(save) {
            require(pos > 0 && pos < cap, "prefix must leave space for a prediction");
            if(!prefix.p) prefix.reserve(cache_bytes);
            saved=-1;
            transfer(prefix.p,cache.p,pos);
        } else {
            require(saved>0,"no prefix saved");
            transfer(cache.p,prefix.p,saved);
        }
        gpu(cudaStreamSynchronize(st));
        tap_count=0;
        if(save) saved=pos;
        else pos=saved;
    }

    void copy(void *dst,const void *src,size_t bytes=Row) {
        gpu(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,st));
    }

    void forward(bool predict, bool isolated, Byte *routes=nullptr, bool pair=false,
                 int lane_mask=0, uint64_t patch_mask=0) {
        auto primary = lane_mask==2 ? second_cache.p : cache.p;
        const bool independent = lane_mask==3;
        const bool undo_pair = pair && predict && !independent;
        int mark=0;
        auto tick=[&]() { if(timer) stamp<<<1,1,0,st>>>(timer+mark++); };
        tick();
        auto residual=arena.p+MiB;
        auto scratch=arena.p+5*MiB;
        auto blocks=arena.p+16384;
        auto prev=blocks+4*Row;
        auto blocks2=arena.p+128*1024;
        auto prev2=blocks2+4*Row;
        auto residual2=arena.p+18*MiB;
        // Reference replay and paired execution are mutually exclusive.
        auto y=[&](int i){return reference+i*Row;};
        auto x=[&](int i){return states+i*Row;};
        auto used=[&](int i){return (isolated?reference:states)+i*Row;};
        if(!has_embedding) ink_embed(weights,&in->token,x(0),st);
        if(pair) ink_embed(weights,&in[1].token,y(0),st);
        tick();
        int before=0;
        for(int visit=0;visit<48;++visit) {
            const int layer=logical(visit);
            const bool repeat=visit>=18 && visit<42;
            if(layer==6 && repeat) {
                // Save the previous pass's layer 11 and 17 endpoints, then
                // restart from the pre-loop state and the original block 0.
                copy(prev,used(before-6*7));
                copy(prev+Row,used(before));
                if(pair) {
                    copy(prev2,y(before-6*7));
                    copy(prev2+Row,y(before));
                }
                before=6*7;
            }
            int first=1+visit*7;
            auto postcache=primary+layout.offset[visit];
            auto other=independent ? second_cache.p+layout.offset[visit] : postcache;
            auto save=undo+visit*Saved;
            ink_pre(weights,layer,blocks,used(before),repeat?prev:nullptr,
                    x(first),x(first+1),x(first+2),residual,st);
            if(pair) ink_pre(weights,layer,blocks2,y(before),repeat?prev2:nullptr,
                             y(first),y(first+1),y(first+2),residual2,st);
            tick();
            if(pair)
                ink_attention_pair(weights,layer,x(first),x(first+1),x(first+2),
                                   y(first),y(first+1),y(first+2),x(first+3),y(first+3),
                                   postcache+Post,cap,&in->position,&in[1].position,scratch,st,
                                   undo_pair ? save+2*History : nullptr,
                                   independent ? other+Post : nullptr);
            else
                ink_attention(weights,layer,used(first),used(first+1),used(first+2),x(first+3),
                              postcache+Post,cap,&in->position,scratch,st);
            tick();
            // The first loop pass has no previous endpoints to gate in.
            ink_mid(weights,layer,blocks,used(before),used(first+3),postcache,x(first+4),residual,st,
                    1,nullptr,nullptr,repeat);
            if(pair) {
                if(undo_pair) copy(save,postcache,History);
                ink_mid(weights,layer,blocks2,y(before),y(first+3),other,y(first+4),residual2,st,
                        1,nullptr,nullptr,repeat);
            }
            tick();
            if(pair)
                ink_moe_pair(weights,layer,x(first+4),y(first+4),x(first+5),y(first+5),scratch,st);
            else
                ink_moe(weights,layer,used(first+4),x(first+5),scratch,st,
                        routes ? routes+visit*RouteSize : nullptr);
            tick();
            // Diagnostics overwrite only the selected *output*, after the
            // actual router and experts ran. The normal stream is unchanged.
            if(patch_mask & (uint64_t(1)<<visit)) copy(x(first+5),y(visit));
            ink_post(weights,layer,used(first+5),postcache,x(first+6),residual,st);
            if(layer%6==0) copy(blocks+(layer/6)*Row,used(before));
            if(pair) {
                if(undo_pair) copy(save+History,postcache+History,History);
                ink_post(weights,layer,y(first+5),other,y(first+6),residual2,st);
                if(layer%6==0) copy(blocks2+(layer/6)*Row,y(before));
            }
            before=first+6;
            if(layer==17) {
                const int pass=1+(visit-17)/12;
                if(!pair) intervene<<<9,256,0,st>>>(in,pass,reinterpret_cast<__nv_bfloat16*>(x(before)),delta);
            }
            tick();
        }
        ink_final(weights,blocks,used(before),x(337),st);
        if(pair && predict) ink_final(weights,blocks2,y(before),y(337),st);
        tick();
        if(predict) {
            auto weight=weights.at("model.llm.unembed.weight");
            int status;
            if(packed_head.p) {
                status=pair ? (fp32_head ? ink_head_pair_packed_fp32 : ink_head_pair_packed)(x(337),y(337),weight,packed_head.p,
                                                    scores,scores2,id,id+1,st)
                            : (fp32_head ? ink_head_packed_fp32 : ink_head_packed)(used(337),weight,packed_head.p,scores,id,st);
            } else {
                status=pair ? (fp32_head ? ink_head_pair_fp32 : ink_head_pair)(x(337),y(337),weight,scores,scores2,id,id+1,st)
                            : (fp32_head ? ink_head_fp32 : ink_head)(used(337),weight,scores,id,st);
            }
            require(status==0,"head launch failed");
        }
        tick();
        gpu(cudaGetLastError());
    }

    void publish(uint64_t request, uint64_t step, bool second=false) {
        // Visit outputs persist until the next forward on this stream.
        // Read layer 17 directly, after any endpoint intervention.
        auto p=second ? reference : states;
        ring_ok(ink_submit(ring,request,step,INK_ALL,V,p+126*Row,p+210*Row,p+294*Row,
                           second ? scores2 : scores,id+second,st));
        ++submitted;
    }

    const void *peek(uint64_t request, uint64_t step, uint32_t *chosen) {
        ink_view got{};
        ring_ok(ink_peek(ring,&got));
        require(got.sequence==consumed && got.request_id==request && got.step==step
                && got.mask==INK_ALL && got.bytes==Payload && got.vocab==V && got.sampled_id<V,
                "misattributed trace");
        *chosen=output_ids.empty() ? got.sampled_id : output_ids[got.sampled_id];
        return got.payload;
    }

    void release() {
        ring_ok(ink_release(ring,consumed));
        ++consumed;
    }

    void receive(uint64_t request, uint64_t step, void *record, uint32_t *chosen) {
        std::memcpy(record,peek(request,step,chosen),Payload);
        release();
    }

    void discard() {
        chain=false;
        edit=0;
        // A launch might have failed after forward but before publication.
        // Wait even if there is no outstanding trace in that case.
        auto status=cudaStreamSynchronize(st);
        while(consumed!=submitted) {
            ink_view got{};
            ring_ok(ink_peek(ring,&got));
            ring_ok(ink_release(ring,got.sequence));
            ++consumed;
        }
        gpu(status);
    }

    void abort_work() noexcept {
        failed=true;
        try { discard(); } catch(...) {} // Preserve the original exception.
    }

    int queue(int token, uint64_t request, uint64_t step) {
        require(!lanes && !failed && !edit && !has_embedding,"queued mode requires a healthy decoder without edits");
        tap_count=0;
        if(submitted-consumed==Depth) return INK_AGAIN;
        require(pos<cap,"position exceeds decoder capacity");
        if(chain) {
            require(token==-1 && request==last_request && last_step!=UINT64_MAX &&
                    step==last_step+1,"expected consecutive greedy feedback");
        } else require(token>=0 && token<int(INK_HEAD_INPUT_VOCAB),"expected explicit first token");
        next_input<<<1,1,0,st>>>(in,token,pos,id,reinterpret_cast<const uint32_t*>(device_ids.p));
        gpu(cudaGetLastError());
        if(graphs[1]) gpu(cudaGraphLaunch(graphs[1],st));
        else forward(true,false);
        queued(request,step);
        ++pos;
        return INK_OK;
    }

    void queued(uint64_t request, uint64_t step) {
        publish(request,step);
        // Blocking host wait on this slot avoids polling or waiting for
        // later steps. A slot cannot be reused until receive releases it.
        gpu(cudaEventRecord(ready[(submitted-1)%Depth],st));
        chain=true;
        last_request=request;
        last_step=step;
    }

    void read(uint64_t request, uint64_t step, void *record, uint32_t *chosen) {
        require(!failed && chain && submitted!=consumed,"no queued decision to read");
        require(record && chosen,"missing queued output buffer");
        gpu(cudaEventSynchronize(ready[consumed%Depth]));
        receive(request,step,record,chosen);
    }

    // Prompt execution uses the same visit-local caches, in increasing
    // position order within every convolution and sliding-window update.
    void prompt_forward(Byte *sequence, int N, bool aligned=false, int mask=0, bool fresh=false,
                        int live_end=0) {
        const size_t slab = N*Row;
        static_assert(InkPromptRows == 32 && InkPromptRows <= InkAttentionMaxRows);
        static_assert(16*InkPromptRows*Row + InkAttentionExtra <= 4*MiB);
        const bool large=mma_experts && N>=InkPromptRows;
        auto tokens = reinterpret_cast<int*>(large ? wide.p : prompt.p);
        auto positions = tokens + N;
        auto scratch = arena.p+5*MiB;
        auto residual = large ? wide.p+WideHeader+WideStates : arena.p+MiB;
        static_assert(InkPromptRows*(128<<10) <= 4*MiB);
        auto blocks = large ? wide.p+WideHeader : prompt.p+256;
        auto previous = blocks+4*slab;
        auto entrance = previous+2*slab;
        auto endpoint = entrance+slab;
        auto hidden = endpoint+slab;
        auto next = hidden+slab;
        auto q = next+slab, k = q+slab, v = k+slab;
        auto attn = v+slab, input = attn+slab, output = input+slab;
        int mark=0;
        auto tick=[&]() { if(timer) stamp<<<1,1,0,st>>>(timer+mark++); };
        tick();
        ink_embed(weights,tokens,hidden,st,N);
        tick();
        for(int visit=0;visit<48;++visit) {
            int layer=logical(visit);
            bool repeat=visit>=18 && visit<42;
            auto postcache=sequence+layout.offset[visit];
            auto snapshot=aligned ? prefix.p+layout.offset[visit] : nullptr;
            const int cut=N-64;
            if(visit==6) copy(entrance,hidden,slab);
            if(layer==6 && repeat) {
                gpu(cudaMemcpy2DAsync(previous,2*Row,endpoint,Row,Row,N,cudaMemcpyDeviceToDevice,st));
                gpu(cudaMemcpy2DAsync(previous+Row,2*Row,hidden,Row,Row,N,cudaMemcpyDeviceToDevice,st));
                copy(hidden,entrance,slab);
            }
            auto extra=large && blas ? residual+WideResidual : nullptr;
            const bool shared_input=ink_pre(weights,layer,blocks,hidden,repeat?previous:nullptr,
                                            q,k,v,residual,st,N,extra,mask!=0);
            const auto* key_input=shared_input?q:k;
            const auto* value_input=shared_input?q:v;
            tick();
            auto save=undo+visit*Saved;
            // Commit each causal tile before any later tile reads its KV.
            // Only the final tile's undo state survives the visit.
            InkHistories histories;
            if(mask) {
                void* kv[4];
                for(int i=0,j=0;i<4;++i) if(mask & (1<<i)) {
                    auto row=lane_cache(i)+layout.offset[visit];
                    histories.cache[j]=row;
                    kv[j++]=row+Post;
                }
                ink_attention_lanes(weights,layer,q,key_input,value_input,attn,
                                    kv,cap,positions,scratch,st,N,compact);
            } else if(blas && N>InkPromptRows) {
                // The expert workspace is idle throughout attention.
                static_assert(InkWideScratch>=InkAttentionWideExtra);
                for (int t=0; t<N; t+=InkAttentionWideRows) {
                    int rows=std::min(N-t,InkAttentionWideRows);
                    size_t off=t*Row;
                    ink_attention_wide(weights,layer,q+off,key_input+off,value_input+off,
                                       attn+off,postcache+Post,cap,positions+t,
                                       scratch,st,rows,save+2*History,residual+WideResidual,blas,
                                       snapshot ? snapshot+Post : nullptr,cut,fresh && !t,live_end,
                                       linear_continuations && live_end && rows>=256);
                }
            } else for(int t=0;t<N;t+=InkPromptRows) {
                int rows=std::min(N-t,InkPromptRows);
                size_t off=t*Row;
                ink_attention_block(weights,layer,q+off,key_input+off,value_input+off,
                                    attn+off,postcache+Post,cap,positions+t,scratch,st,rows,save+2*History,
                                    prompt.p+256+4*MiB-InkAttentionExtra,mma_attention);
            }
            tick();
            ink_mid(weights,layer,blocks,hidden,attn,postcache,input,residual,st,N,save,extra,repeat,mask ? &histories : nullptr);
            tick();
            if(large) ink_moe_wide(weights,layer,input,output,residual+WideResidual,st,N,nvfp4);
            else ink_moe_block(weights,layer,input,output,scratch,st,N,mma_experts && N>=9);
            tick();
            ink_post(weights,layer,output,postcache,next,residual,st,N,save+History,mask ? &histories : nullptr);
            if(snapshot) {
                // Raw inputs to the two depthwise convolutions, oldest first.
                copy(snapshot,attn+(cut-3)*Row,History);
                copy(snapshot+History,output+(cut-3)*Row,History);
            }
            if(layer%6==0)
                gpu(cudaMemcpy2DAsync(blocks+(layer/6)*Row,4*Row,hidden,Row,Row,N,cudaMemcpyDeviceToDevice,st));
            std::swap(hidden,next);
            if(layer==11) copy(endpoint,hidden,slab);
            if(layer==17) {
                if(mask) copy(batch_output.p+((visit-17)/12)*4*Row,hidden,slab);
                else copy(states+7*(visit+1)*Row,hidden+(N-1)*Row);
            }
            tick();
        }
        if(mask) {
            auto last=batch_output.p+12*Row;
            for(int t=0;t<N;++t) ink_final(weights,blocks+4*t*Row,hidden+t*Row,last+t*Row,st);
            auto logits=reinterpret_cast<float*>(last+4*Row);
            auto head=exceptions ? ink_head_sparse_lanes : ink_head_lanes;
            auto raw=exceptions ? exceptions : weights.at("model.llm.unembed.weight");
            require(head(N,last,raw,packed_head.p,logits,id,fp32_head,st)==0,"batch head launch failed");
        } else ink_final(weights,blocks+4*(N-1)*Row,hidden+(N-1)*Row,states+337*Row,st);
        tick();
        if(timer) stamp<<<1,1,0,st>>>(timer+243);
        gpu(cudaGetLastError());
    }

    // The extra 256 bytes after the endpoints, final rows and logits.
    ink_choice *choices() {
        return reinterpret_cast<ink_choice*>(batch_output.p+4*Payload+4*Row);
    }

    template<bool Restore>
    void preserve_lanes(int mask) {
        LaneState state{};
        for(int i=0;i<4;++i) {
            state.cache[i]=lane_cache(i);
            state.pos[i]=lane_pos[i];
        }
        constexpr int blocks=(UndoStride+4095)/4096;
        lane_undo<Restore><<<dim3(blocks,48,4),256,0,st>>>(layout,state,lane_backup.p,mask,compact);
        gpu(cudaGetLastError());
    }

    void cancel_ahead() {
        if(!ahead) return;
        preserve_lanes<true>(ahead);
        gpu(cudaStreamSynchronize(st));
        ahead=0;
        ++cancelled;
    }

    void launch_lanes(int mask,int n) {
        auto launch=[&] { prompt_forward(cache.p,n,false,mask); };
        int g=LaneGraph+mask;
        if(graphs[0] && !graphs[g]) capture(g,launch);
        if(graphs[g]) gpu(cudaGraphLaunch(graphs[g],st));
        else launch();
    }

    // Only the forward runs ahead. Its endpoints stay on device until
    // the scheduler confirms this exact batch. The ring therefore never
    // holds more than four records, including across a cancellation.
    void expect_next(int mask,const ink_lane *slots,const ink_sampling_batch &batch) {
        sampled=0;
        for(int i=0,j=0;i<4;++i) if(mask & (1<<i)) {
            if(lane_pos[i]>=cap || slots[i].step==UINT64_MAX) return;
            int index=batch.choices[j++].token;
            auto& next=expected[i];
            next.token=output_ids.empty() ? index : int(output_ids[index]);
            next.request=slots[i].request;
            next.step=slots[i].step+1;
        }
        sampled=mask;
    }

    void start_ahead() {
        require(sampled && !ahead && !failed && submitted!=consumed,"no fresh lane decisions");
        int mask=sampled, n=__builtin_popcount(mask);
        sampled=0;
        if(!lane_backup.p) lane_backup.reserve(4*48*UndoStride);
        preserve_lanes<false>(mask);
        lane_feedback<<<1,n,0,st>>>(reinterpret_cast<int*>(prompt.p),n,choices(),
                                   reinterpret_cast<uint32_t*>(device_ids.p));
        gpu(cudaGetLastError());
        launch_lanes(mask,n);
        ahead=mask;
        ++launches;
    }

    // Compact only active lanes. The mask is part of the graph key, while
    // tokens and absolute positions are supplied on every replay.
    void four_step(ink_lane *slots, bool borrow=false, ink_sampling_batch *batch=nullptr) {
        require(lanes==4 && slots && !failed && submitted==consumed,"four lanes unavailable");
        sampled=0;
        int mask=0, n=0;
        for(int i=0;i<4;++i) {
            auto& item=slots[i];
            if(item.token==-1 && !item.record) continue;
            require(item.token>=0 && item.token<int(INK_HEAD_INPUT_VOCAB) && lane_pos[i]<cap,"invalid lane input");
            require(!batch || item.record,"sampling requires a prediction for every active lane");
            if(!borrow)
                for(int j=0;j<i;++j) require(!item.record || item.record!=slots[j].record,"aliased outputs");
            mask |= 1<<i;
            lane_input[n++]=item.token;
        }
        require(n>0,"empty batch");
        bool reuse=ahead==mask;
        for(int i=0;reuse && i<4;++i) if(mask & (1<<i)) {
            auto& item=slots[i];
            reuse=item.record && item.token==expected[i].token && item.request==expected[i].request &&
                  item.step==expected[i].step;
        }
        if(reuse) {
            ahead=0;
            ++reused;
        } else {
            cancel_ahead();
            if (compact)
                for (int i=0;i<4;i++) if (mask & (1<<i)) key_format(i,true);
            for(int i=0,j=n;i<4;++i) if(mask & (1<<i)) lane_input[j++]=lane_pos[i];
            gpu(cudaMemcpyAsync(prompt.p,lane_input,2*n*sizeof(int),cudaMemcpyHostToDevice,st));
            launch_lanes(mask,n);
        }
        auto logits=reinterpret_cast<float*>(batch_output.p+16*Row);
        for(int i=0,j=0;i<4;++i) if(mask & (1<<i)) {
            auto& item=slots[i];
            if(item.record) {
                auto p=batch_output.p+j*Row;
                ring_ok(ink_submit(ring,item.request,item.step,INK_ALL,V,p,p+4*Row,p+8*Row,
                                   logits+j*V,id+j,st));
                ++submitted;
            }
            ++j;
        }
        if(batch) {
            // The sampler reads the head output in stream order and returns
            // after the compact decisions (and earlier traces) are ready.
            if(auto error=batch->sample(batch,st,n,V,logits,id,choices()))
                throw std::runtime_error(error);
            for(int j=0;j<n;++j) {
                auto choice=batch->choices[j];
                require(unsigned(choice.token)<V && choice.retained>0 && choice.retained<=int(V),
                        "invalid sampled choice");
            }
        } else gpu(cudaStreamSynchronize(st));
        for(int i=0;i<4;++i) if(mask & (1<<i)) {
            auto& item=slots[i];
            if(!borrow && item.record) receive(item.request,item.step,item.record,&item.selected);
            ++lane_pos[i];
        }
        if(batch) expect_next(mask,slots,*batch);
    }

    // Always compute the last row's final norm. Both ordinary prefill and
    // a first prediction can then reuse one captured graph for this shape.
    void block(const int32_t *ids,int n,int slot,bool aligned=false) {
        int& position=slot<0 ? pos : lane_pos[slot];
        auto sequence=slot<0 ? cache.p : lane_cache(slot);
        int g=PromptGraph+(slot==1 ? InkPromptRows : 0)+n-1;
        if(!prompt.p) prompt.reserve(4*MiB+256);
        auto destination=prompt.p;
        if(mma_experts && n>=InkPromptRows) {
            if(!wide.p) wide.reserve(WideHeader+WideStates+WideResidual+InkWideScratch);
            destination=wide.p;
            if(n>InkPromptRows) {
                require(n<=max_window && (n%InkPromptRows==0 || (partial_tiles && !aligned)),
                        "invalid wide graph");
                g=aligned ? AlignedGraph+n/64-2 : (!position ? FreshGraph : WideGraph)+n/InkPromptRows-2;
            }
        }
        // Avoid retaining a graph for every (slot, length, fresh) triple.
        // The legacy two-slot small prompt graphs have fixed cache addresses.
        // A partial tile cannot use a graph captured for a shorter prompt.
        // Wide continuation graphs are keyed by length, not starting
        // position. A reduced attention stride is valid for this call only.
        int live_end=partial_tiles && n>InkPromptRows && position ? position+n : 0;
        bool reusable=(slot<0 || (lanes==2 && n<=InkPromptRows)) &&
                      (n<=InkPromptRows || n%InkPromptRows==0) && !live_end;
        for(int i=0;i<n;++i) { prompt_input[i]=ids[i]; prompt_input[n+i]=position+i; }
        gpu(cudaMemcpyAsync(destination,prompt_input,2*n*sizeof(int),cudaMemcpyHostToDevice,st));
        if(reusable && graphs[g]) gpu(cudaGraphLaunch(graphs[g],st));
        else {
            // Launch real work first. Record the same schedule for future
            // calls while the GPU is busy. Capture only records commands.
            prompt_forward(sequence,n,aligned,0,!position,live_end);
            if(graphs[0] && reusable) capture(g,[&] { prompt_forward(sequence,n,aligned,0,!position); });
        }
        position+=n;
    }

    void queue_prompt(const int32_t *ids,int count,uint64_t request,bool snapshot,bool aligned=false) {
        require(!lanes && !chain && !edit && !has_embedding && !failed && submitted==consumed,
                "prompt prediction unavailable");
        require(ids && count>=2 && count<=max_window && count<=cap-pos &&
                (count<=InkPromptRows || count%InkPromptRows==0),"invalid prediction block");
        for(int i=0;i<count;++i) require(ids[i]>=0 && ids[i]<int(INK_HEAD_INPUT_VOCAB),"invalid prompt token");
        tap_count=0;
        if(aligned) require(blas && !pos && count>=128 && count%64==0,"invalid aligned prompt");
        if(snapshot || aligned) {
            if(!prefix.p) prefix.reserve(cache_bytes);
            saved=-1;
        }
        block(ids,count,-1,aligned);
        if(aligned) saved=pos-64;
        auto weight=weights.at("model.llm.unembed.weight");
        auto row=states+337*Row;
        int status=packed_head.p
            ? (fp32_head ? ink_head_packed_fp32 : ink_head_packed)(row,weight,packed_head.p,scores,id,st)
            : (fp32_head ? ink_head_fp32 : ink_head)(row,weight,scores,id,st);
        require(status==0,"head launch failed");
        if(timer) stamp<<<1,1,0,st>>>(timer+243);
        // The next GPU feedback step increments the previous position.
        next_input<<<1,1,0,st>>>(in,ids[count-1],pos-1,id);
        gpu(cudaGetLastError());
        queued(request,0);
        if(snapshot) {
            // The live cache includes the last row. The snapshot excludes
            // it. As in pair rejection, replay writes its KV slot before
            // reading it, including after a window wrap. Keep the earlier
            // convolution histories. This runs before later queued steps.
            transfer(prefix.p,cache.p,pos-1,undo);
            saved=pos-1;
        }
    }

    void prefill(const int32_t *ids,int count,int slot=-1) {
        require(!chain && !edit && !has_embedding && !failed,"prefill unavailable");
        tap_count=0;
        require(lanes ? (slot>=0 && slot<lanes) : slot==-1,"wrong prefill mode");
        int& position=lanes ? lane_pos[slot] : pos;
        require(ids && count>0 && count<=cap-position,"invalid prompt length");
        for(int i=0;i<count;++i) require(ids[i]>=0 && ids[i]<int(INK_HEAD_INPUT_VOCAB),"invalid prompt token");
        if (slot>=0) {
            cancel_ahead();
            key_format(slot,false);
        }
        while(count>=3) {
            int n=std::min(count,InkPromptRows);
            if(mma_experts && count>=InkPromptRows)
                n=std::min(partial_tiles ? count : count-count%InkPromptRows,max_window);
            block(ids,n,slot);
            gpu(cudaStreamSynchronize(st));
            ids+=n;
            count-=n;
        }
        if(!lanes) {
            for(;count>=2;count-=2,ids+=2) pair(ids[0],ids[1],0,0,nullptr,nullptr);
            if(count) step(*ids,0,0,nullptr,nullptr,nullptr,nullptr);
            return;
        }
        if(lanes==4) {
            if(count) {
                block(ids,count,slot);
                gpu(cudaStreamSynchronize(st));
            }
            return;
        }
        // Consecutive positions within ONE lane for the partial block.
        const int pg=slot ? 10 : 2;
        for(;count>=2;count-=2,ids+=2) {
            if(graphs[0] && !graphs[pg])
                capture(pg,[&] { forward(false,false,nullptr,true,1<<slot); });
            step_input[0]={ids[0],position,0};
            step_input[1]={ids[1],position+1,0};
            gpu(cudaMemcpyAsync(in,step_input,sizeof(step_input),cudaMemcpyHostToDevice,st));
            if(graphs[pg]) gpu(cudaGraphLaunch(graphs[pg],st));
            else forward(false,false,nullptr,true,1<<slot);
            gpu(cudaStreamSynchronize(st));
            position+=2;
        }
        if(count) {
            ink_lane slots[2]{};
            slots[slot].token=*ids;
            slots[1-slot].token=-1;
            lane_step(slots);
        }
    }

    int pair(int a, int b, uint64_t request, uint64_t step, void *records, uint32_t *tokens) {
        require(!lanes && !chain && !edit && !has_embedding && !failed && pos+1<cap,"paired step unavailable");
        require(a>=0 && b>=0 && a<int(INK_HEAD_INPUT_VOCAB) && b<int(INK_HEAD_INPUT_VOCAB),"invalid paired input");
        const bool predict=records!=nullptr;
        require(predict==(tokens!=nullptr) && step!=UINT64_MAX,"invalid paired outputs");
        step_input[0]={a,pos,0};
        step_input[1]={b,pos+1,0};
        gpu(cudaMemcpyAsync(in,step_input,sizeof(step_input),cudaMemcpyHostToDevice,st));
        if(graphs[2+predict]) gpu(cudaGraphLaunch(graphs[2+predict],st));
        else forward(predict,false,nullptr,true);
        if(!predict) {
            gpu(cudaStreamSynchronize(st));
            pos+=2;
            return 2;
        }
        // Verify the proposed input against the target model's own winner.
        // Only accepted rows are ever published to the reader.
        publish(request,step);
        gpu(cudaStreamSynchronize(st));
        receive(request,step,records,tokens);
        ++pos;
        if(tokens[0]==uint32_t(b)) {
            publish(request,step+1,true);
            gpu(cudaStreamSynchronize(st));
            receive(request,step+1,static_cast<Byte*>(records)+Payload,tokens+1);
            ++pos;
            return 2;
        }
        // Recompute only position pos. Its KV slot will be overwritten before
        // any key/value read, even on a wrap. Causal convolutions also depend
        // on the previous three inputs, so restore them to just after a.
        for(int v=0;v<48;++v) {
            auto dst=cache.p+layout.offset[v], src=undo+v*Saved;
            copy(dst,src,2*History);
            copy(dst+Post,src+2*History,KVHistory);
        }
        gpu(cudaStreamSynchronize(st));
        return 1;
    }

    void step(int token, uint64_t request, uint64_t step, void *record, uint32_t *chosen,
              void *debug, const void *oracle, void *routes=nullptr,
              const void *patches=nullptr, uint64_t patch_mask=0) {
        require(!lanes && !chain,"serial stepping unavailable");
        require(!failed && pos < cap && token>=0 && token<int(INK_HEAD_INPUT_VOCAB), "invalid token or position");
        require((record==nullptr)==(chosen==nullptr), "incomplete output buffers");
        require(!oracle || (!edit && !has_embedding), "isolated replay cannot be steered");
        require((patches!=nullptr)==(patch_mask!=0) && !(patch_mask>>48) &&
                (!patch_mask || (!oracle && !edit && !has_embedding)), "invalid MLP replay");
        step_input[0]={token,pos,edit};
        gpu(cudaMemcpyAsync(in,step_input,sizeof(Input),cudaMemcpyHostToDevice,st));
        const bool predict=record!=nullptr;
        if(oracle) gpu(cudaMemcpyAsync(reference,oracle,Debug,cudaMemcpyHostToDevice,st));
        if(patches) gpu(cudaMemcpyAsync(reference,patches,48*Row,cudaMemcpyHostToDevice,st));
        Byte *trace=routes ? arena.p+96*1024 : nullptr;
        if(!patches && !oracle && !routes && !has_embedding && graphs[predict]) gpu(cudaGraphLaunch(graphs[predict],st));
        else forward(predict,oracle!=nullptr,trace,false,0,patch_mask);
        if(routes) gpu(cudaMemcpyAsync(routes,trace,Routes,cudaMemcpyDeviceToHost,st));
        if(debug) gpu(cudaMemcpyAsync(debug,states,Debug,cudaMemcpyDeviceToHost,st));
        if(predict) publish(request,step);
        gpu(cudaStreamSynchronize(st));
        if(predict) receive(request,step,record,chosen);
        ++pos;
        edit=0;
        has_embedding=false;
    }
};

extern "C" const char *ink_failure() { return failure.c_str(); }
extern "C" int ink_fp32_head(const ink_decoder *d) {
    return d ? int(d->fp32_head) : -1;
}
extern "C" int ink_tensor_prefill(const ink_decoder *d) {
    return d ? (d->mma_experts ? d->max_window : 0) + int(d->mma_attention) : -1;
}
extern "C" int ink_nvfp4_prefill(const ink_decoder *d) {
    return d ? int(d->nvfp4)+int(d->row_major) : -1;
}
extern "C" int ink_prepare_device() {
    try { gpu(cudaSetDevice(0)); return 0; }
    catch(const std::exception& e) { failure=e.what(); return -1; }
}
#ifdef INK_8859_1
extern "C" ink_decoder *ink_open_8859_1(int fd,const ink_tensor *table,size_t n,int capacity,
                                       int graph,const uint32_t *ids,size_t count) {
#else
extern "C" ink_decoder *ink_open(int fd,const ink_tensor *table,size_t n,int capacity,int graph) {
#endif
    try {
        auto d=std::make_unique<ink_decoder>();
        cudaDeviceProp p{};
        gpu(cudaGetDeviceProperties(&p,0));
        require(p.major==12 && p.minor==1 && p.integrated && p.canMapHostMemory, "expected a GB10");
        gpu(cudaSetDevice(0));
        require(!(graph & 32),"direct file mapping retired due to inconsistent cold traces");
        // On a shared-memory machine the just-verified shard can occupy
        // the pages CUDA needs to allocate the model and packed matrices.
        // Only advise on the caller's file, never the system page cache.
        if(graph & 64) posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
#ifdef INK_8859_1
        d->restrict_head(ids,count);
#endif
        d->load(fd,table,n);
        if(graph & 64) posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
        d->init(capacity,graph);
        return d.release();
    } catch(const std::exception& e) { failure=e.what(); return nullptr; }
}
extern "C" void ink_close(ink_decoder *d) { delete d; }
extern "C" int ink_compact_decode(const ink_decoder *d) { return d && d->compact; }
extern "C" int ink_partial_tiles(const ink_decoder *d) { return d && d->partial_tiles; }
extern "C" int ink_linear_continuations(const ink_decoder *d) { return d && d->linear_continuations; }
extern "C" int ink_lanes_enable(ink_decoder *d) {
    try { require(d,"null decoder"); d->enable_lanes(); return 0; }
    catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_four_enable(ink_decoder *d) {
    try { require(d,"null decoder"); d->enable_lanes(4); return 0; }
    catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_four_step(ink_decoder *d,ink_lane slots[4]) {
    try { require(d,"null decoder"); d->four_step(slots); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_begin(ink_decoder *d,ink_lane slots[4]) {
    try { require(d,"null decoder"); d->four_step(slots,true); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_sample(ink_decoder *d,ink_lane slots[4],ink_sampling_batch *batch) {
    try {
        require(d && batch && batch->sample,"missing lane sampler");
        d->four_step(slots,true,batch);
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_ahead(ink_decoder *d) {
    try {
        require(d && d->lanes==4,"lanes unavailable");
        d->start_ahead();
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_cancel(ink_decoder *d) {
    try {
        require(d && d->lanes==4 && !d->failed && d->submitted==d->consumed,"invalid lane cancellation");
        d->cancel_ahead();
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_feedback_counts(const ink_decoder *d,uint64_t counts[3]) {
    if(!d || !counts || d->failed || d->lanes!=4) {
        failure="invalid lane counters";
        return -1;
    }
    counts[0]=d->launches;
    counts[1]=d->reused;
    counts[2]=d->cancelled;
    return 0;
}
extern "C" int ink_four_peek(ink_decoder *d,ink_lane *slot) {
    try {
        require(d && d->lanes==4 && !d->failed && slot,"invalid four-lane read");
        slot->record=const_cast<void*>(d->peek(slot->request,slot->step,&slot->selected));
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_four_release(ink_decoder *d) {
    try { require(d && d->lanes==4 && !d->failed,"invalid four-lane release"); d->release(); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_lane_snapshot(ink_decoder *d,int slot,int save) {
    try { require(d,"null decoder"); d->lane_snapshot(slot,save); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_lane_fork(ink_decoder *d,int slot,int save) {
    try { require(d,"null decoder"); d->lane_snapshot(slot,save,1); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_lane_prefill(ink_decoder *d,int slot,const int32_t *ids,int count) {
    try { require(d && d->lanes,"lanes unavailable"); d->prefill(ids,count,slot); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_lane_reset(ink_decoder *d,int slot) {
    try { require(d,"null decoder"); d->reset_lane(slot); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_lanes_step(ink_decoder *d,ink_lane slots[2]) {
    try { require(d,"null decoder"); d->lane_step(slots); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_input_embedding(ink_decoder *d,const void *row) {
    try {
        require(d && !d->lanes && !d->chain && !d->failed,"embedding replacement unavailable");
        if(row) {
            gpu(cudaMemcpyAsync(d->states,row,Row,cudaMemcpyHostToDevice,d->st));
            gpu(cudaStreamSynchronize(d->st));
        }
        d->has_embedding=row!=nullptr;
        return 0;
    } catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_prefill(ink_decoder *d,const int32_t *ids,int count) {
    try { require(d,"null decoder"); d->prefill(ids,count); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_queue_prompt(ink_decoder *d,const int32_t *ids,int count,uint64_t request,int snapshot) {
    try { require(d,"null decoder"); d->queue_prompt(ids,count,request,snapshot); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_queue_aligned(ink_decoder *d,const int32_t *ids,int count,uint64_t request) {
    try { require(d,"null decoder"); d->queue_prompt(ids,count,request,false,true); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_save_prefix(ink_decoder *d) {
    try { require(d,"null decoder"); d->checkpoint(true); return 0; }
    catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_restore_prefix(ink_decoder *d) {
    try { require(d,"null decoder"); d->checkpoint(false); return 0; }
    catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_profile(ink_decoder *d, uint64_t *out) {
    try {
        require(d && !d->lanes && d->timer && out,"decoder built without timing markers");
        require(d->submitted==d->consumed,"read queued decisions before profiling");
        gpu(cudaMemcpy(out,d->timer,244*sizeof(uint64_t),cudaMemcpyDeviceToHost));
        return 0;
    } catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_reset(ink_decoder *d) {
    try { require(d,"null decoder"); d->reset(); return 0; }
    catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_edit(ink_decoder *d,int pass,const float *delta) {
    try {
        require(d && pass>=0 && pass<=3 && (!pass || delta),"invalid edit");
        require(!d->lanes && !d->chain && !d->failed,"edits unavailable during queued decoding");
        if(pass) {
            gpu(cudaMemcpyAsync(d->delta,delta,H*sizeof(float),cudaMemcpyHostToDevice,d->st));
            gpu(cudaStreamSynchronize(d->st));
        }
        d->edit=pass;
        return 0;
    } catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_step_patched(ink_decoder *d,int token,uint64_t request,uint64_t step,
                         void *record,uint32_t *selected,void *debug,void *routes,
                         const void *patches,uint64_t mask) {
    try {
        require(d && patches && mask,"missing MLP patch");
        d->step(token,request,step,record,selected,debug,nullptr,routes,patches,mask);
        d->tap_count=1;
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_step_routes(ink_decoder *d,int token,uint64_t request,uint64_t step,
                        void *record,uint32_t *selected,void *debug,const void *reference,void *routes) {
    try {
        require(d,"null decoder");
        d->step(token,request,step,record,selected,debug,reference,routes);
        d->tap_count=1;
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_step(ink_decoder *d,int token,uint64_t request,uint64_t step,
                        void *record,uint32_t *selected,void *debug,const void *reference) {
    return ink_step_routes(d,token,request,step,record,selected,debug,reference,nullptr);
}
extern "C" int ink_queue(ink_decoder *d,int token,uint64_t request,uint64_t step) {
    try {
        require(d,"null decoder");
        return d->queue(token,request,step);
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_pair(ink_decoder *d,int a,int b,uint64_t request,uint64_t step,
                        void *records,uint32_t *tokens) {
    try {
        require(d,"null decoder");
        int n=d->pair(a,b,request,step,records,tokens);
        d->tap_count=records ? n : 0;
        return n;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_last_taps(ink_decoder *d,int count,void *out) {
    try {
        require(d && !d->failed && !d->lanes && !d->chain && out &&
                (count==1 || count==2) && count==d->tap_count,"unavailable MTP taps");
        // Gather pre-visit partials 5,23,41 and final norm in one transfer.
        constexpr int rows[]={35,161,287,337};
        Byte *tmp=d->arena.p+5*MiB;
        for(int i=0;i<count;++i) for(int t=0;t<4;++t)
            d->copy(tmp+(4*i+t)*Row,(i ? d->reference : d->states)+rows[t]*Row);
        gpu(cudaMemcpyAsync(out,tmp,count*4*Row,cudaMemcpyDeviceToHost,d->st));
        gpu(cudaStreamSynchronize(d->st));
        return 0;
    } catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_read(ink_decoder *d,uint64_t request,uint64_t step,
                        void *record,uint32_t *selected) {
    try {
        require(d,"null decoder");
        d->read(request,step,record,selected);
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
extern "C" int ink_discard(ink_decoder *d) {
    try {
        require(d && !d->lanes,"discard unavailable");
        d->discard();
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
