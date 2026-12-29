#include "decoder.h"
#include "attention.h"
#include "moe.h"
#include "residual.h"
#include "../head/inkhead.h"
#include "../inktrace.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace {
using Byte = unsigned char;
constexpr size_t H = 2304, V = 200058, Row = H*2, Payload = 3*Row+4*V;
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
__global__ void next_input(Input *in, int token, int position, const uint32_t *id) {
    if(token == -1) {
        in->token = static_cast<int>(*id);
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

struct Memory {
    Byte *p{};
    void reserve(size_t bytes) { gpu(cudaMalloc(&p, bytes)); }
    ~Memory() { if(p) cudaFree(p); }
};
} // namespace

struct ink_decoder {
    std::unordered_map<std::string,void*> weights;
    Memory model, arena, cache, prefix, packed_head, packed_attn;
    int saved=-1;
    std::array<size_t,48> offset{};
    cudaStream_t st{};
    cudaGraphExec_t graphs[4]{};
    ink_ring *ring{};
    cudaEvent_t ready[Depth]{};
    // Counters track the transport's lifetime sequence, including serial
    // predictions. Never rewind them when the KV cache is reset.
    uint64_t submitted{}, consumed{}, last_request{}, last_step{};
    bool chain=false;
    Input *in{};
    float *delta{};
    Byte *states{}, *reference{}, *passes{};
    Byte *undo{}, *passes2{};
    float *scores2{};
    uint32_t *id{};
    uint64_t *timer{};
    float *scores{};
    size_t cache_bytes{};
    int cap{}, pos{}, edit{};
    bool failed=false;

    ~ink_decoder() {
        if(st) abort_work();
        for(auto e: ready) if(e) cudaEventDestroy(e);
        for(auto g: graphs) if(g) cudaGraphExecDestroy(g);
        if(ring) ink_destroy(ring);
        if(st) cudaStreamDestroy(st);
    }

    void load(int fd, const ink_tensor *table, size_t n) {
        require(fd>=0 && table && n==822, "expected pinned Inkling-2-Mini text tensors");
        size_t need=0;
        for(size_t i=0;i<n;++i) {
            const auto& t=table[i];
            require(t.key && t.bytes && t.bytes <= 1024*MiB && t.offset < 24*1024*MiB, "invalid shard entry");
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
            for(size_t j=0;j<t.bytes;) {
                size_t count=std::min<size_t>(staging.size(),t.bytes-j);
                auto got=pread(fd, staging.data(), count, t.offset+j);
                if(got<0 && errno==EINTR) continue;
                require(got>0,"incomplete checkpoint");
                gpu(cudaMemcpy(dst+j,staging.data(),got,cudaMemcpyHostToDevice));
                j+=got;
            }
            dst+=align_up(t.bytes);
        }
    }

    void init(int capacity, int options) {
        require(capacity>0 && capacity<=32768,"invalid capacity");
        cap=capacity;
        gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        arena.reserve(26*MiB);
        in=reinterpret_cast<Input*>(arena.p);
        delta=reinterpret_cast<float*>(arena.p+256);
        states=arena.p+13*MiB;
        reference=states+Debug;
        passes=reference+Debug;
        scores=reinterpret_cast<float*>(passes+3*Row);
        id=reinterpret_cast<uint32_t*>(scores+V);
        undo=arena.p+22*MiB;
        passes2=arena.p+24*MiB;
        scores2=reinterpret_cast<float*>(passes2+3*Row);
        require(reinterpret_cast<Byte*>(id+2)<=arena.p+18*MiB &&
                reinterpret_cast<Byte*>(scores2+V)<=arena.p+26*MiB,"workspace overflow");
        for(int i=0;i<48;i++) {
            offset[i]=cache_bytes;
            cache_bytes+=Post+align_up(ink_attention_bytes(cap,logical(i)));
        }
        cache.reserve(cache_bytes);
        ring_ok(ink_create(&ring,Depth,V));
        for(auto& e: ready)
            gpu(cudaEventCreateWithFlags(&e,cudaEventDisableTiming | cudaEventBlockingSync));
        if(options & 2) timer=reinterpret_cast<uint64_t*>(arena.p+65536);
        if(options & 4) {
            ink_prepare_hf_scales(weights,st);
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
                cudaGraph_t g{};
                gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
                try { forward(t&1,false,nullptr,t>=2); }
                catch (...) {
                    cudaStreamEndCapture(st,&g);
                    if(g) cudaGraphDestroy(g);
                    throw;
                }
                gpu(cudaStreamEndCapture(st,&g));
                auto e=cudaGraphInstantiate(&graphs[t],g,0);
                cudaGraphDestroy(g);
                gpu(e);
            }
        }
        reset();
    }

    void reset() {
        require(!failed, "discard decoder after a failed step");
        if(chain) discard();
        // Attention addresses only positions <= pos. Unwritten KV tails
        // never participate. Clear histories for all independent visits.
        gpu(cudaMemsetAsync(cache.p,0,cache_bytes,st));
        gpu(cudaStreamSynchronize(st));
        pos=edit=0;
    }

    void checkpoint(bool save) {
        require(!failed && !chain && !edit, "finish the request before checkpointing");
        if(save) {
            require(pos > 0 && pos < cap, "prefix must leave space for a prediction");
            if(!prefix.p) prefix.reserve(cache_bytes);
            saved=-1;
            copy(prefix.p,cache.p,cache_bytes);
        } else {
            require(saved>0,"no prefix saved");
            copy(cache.p,prefix.p,cache_bytes);
        }
        gpu(cudaStreamSynchronize(st));
        if(save) saved=pos;
        else pos=saved;
    }

    void copy(void *dst,const void *src,size_t bytes=Row) {
        gpu(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,st));
    }

    void forward(bool predict, bool isolated, Byte *routes=nullptr, bool pair=false) {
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
        ink_embed(weights,&in->token,x(0),st);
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
            auto postcache=cache.p+offset[visit];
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
                                   predict ? save+2*History : nullptr);
            else
                ink_attention(weights,layer,used(first),used(first+1),used(first+2),x(first+3),
                              postcache+Post,cap,&in->position,scratch,st);
            tick();
            ink_mid(weights,layer,blocks,used(before),used(first+3),postcache,x(first+4),residual,st);
            if(pair) {
                if(predict) copy(save,postcache,History);
                ink_mid(weights,layer,blocks2,y(before),y(first+3),postcache,y(first+4),residual2,st);
            }
            tick();
            if(pair)
                ink_moe_pair(weights,layer,x(first+4),y(first+4),x(first+5),y(first+5),scratch,st);
            else
                ink_moe(weights,layer,used(first+4),x(first+5),scratch,st,
                        routes ? routes+visit*RouteSize : nullptr);
            tick();
            ink_post(weights,layer,used(first+5),postcache,x(first+6),residual,st);
            if(layer%6==0) copy(blocks+(layer/6)*Row,used(before));
            if(pair) {
                if(predict) copy(save+History,postcache+History,History);
                ink_post(weights,layer,y(first+5),postcache,y(first+6),residual2,st);
                if(layer%6==0) copy(blocks2+(layer/6)*Row,y(before));
            }
            before=first+6;
            if(layer==17) {
                const int pass=1+(visit-17)/12;
                if(!pair) intervene<<<9,256,0,st>>>(in,pass,reinterpret_cast<__nv_bfloat16*>(x(before)),delta);
                copy(passes+(pass-1)*Row,x(before));
                if(pair) copy(passes2+(pass-1)*Row,y(before));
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
                status=pair ? ink_head_pair_packed(x(337),y(337),weight,packed_head.p,
                                                    scores,scores2,id,id+1,st)
                            : ink_head_packed(used(337),weight,packed_head.p,scores,id,st);
            } else {
                status=pair ? ink_head_pair(x(337),y(337),weight,scores,scores2,id,id+1,st)
                            : ink_head(used(337),weight,scores,id,st);
            }
            require(status==0,"head launch failed");
        }
        tick();
        gpu(cudaGetLastError());
    }

    void publish(uint64_t request, uint64_t step, bool second=false) {
        auto p=second ? passes2 : passes;
        ring_ok(ink_submit(ring,request,step,INK_ALL,V,p,p+Row,p+2*Row,second ? scores2 : scores,id+second,st));
        ++submitted;
    }

    void receive(uint64_t request, uint64_t step, void *record, uint32_t *chosen) {
        ink_view got{};
        ring_ok(ink_peek(ring,&got));
        const bool valid=got.sequence==consumed && got.request_id==request && got.step==step
                && got.mask==INK_ALL && got.bytes==Payload && got.vocab==V && got.sampled_id<V;
        if(valid) {
            std::memcpy(record,got.payload,Payload);
            *chosen=got.sampled_id;
        }
        ring_ok(ink_release(ring,got.sequence));
        ++consumed;
        require(valid,"misattributed trace");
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
        require(!failed && !edit,"queued mode requires a healthy decoder without edits");
        if(submitted-consumed==Depth) return INK_AGAIN;
        require(pos<cap,"position exceeds decoder capacity");
        if(chain) {
            require(token==-1 && request==last_request && last_step!=UINT64_MAX &&
                    step==last_step+1,"expected consecutive greedy feedback");
        } else require(token>=0 && token<int(V),"expected explicit first token");
        next_input<<<1,1,0,st>>>(in,token,pos,id);
        gpu(cudaGetLastError());
        if(graphs[1]) gpu(cudaGraphLaunch(graphs[1],st));
        else forward(true,false);
        publish(request,step);
        // Blocking host wait on this slot avoids polling or waiting for
        // later steps. A slot cannot be reused until receive releases it.
        gpu(cudaEventRecord(ready[(submitted-1)%Depth],st));
        ++pos;
        chain=true;
        last_request=request;
        last_step=step;
        return INK_OK;
    }

    void read(uint64_t request, uint64_t step, void *record, uint32_t *chosen) {
        require(!failed && chain && submitted!=consumed,"no queued decision to read");
        require(record && chosen,"missing queued output buffer");
        gpu(cudaEventSynchronize(ready[consumed%Depth]));
        receive(request,step,record,chosen);
    }

    int pair(int a, int b, uint64_t request, uint64_t step, void *records, uint32_t *tokens) {
        require(!chain && !edit && !failed && pos+1<cap,"paired step unavailable");
        require(a>=0 && b>=0 && a<int(V) && b<int(V),"invalid paired input");
        const bool predict=records!=nullptr;
        require(predict==(tokens!=nullptr) && step!=UINT64_MAX,"invalid paired outputs");
        Input host[]={{a,pos,0},{b,pos+1,0}};
        gpu(cudaMemcpyAsync(in,host,sizeof(host),cudaMemcpyHostToDevice,st));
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
            auto dst=cache.p+offset[v], src=undo+v*Saved;
            copy(dst,src,2*History);
            copy(dst+Post,src+2*History,KVHistory);
        }
        gpu(cudaStreamSynchronize(st));
        return 1;
    }

    void step(int token, uint64_t request, uint64_t step, void *record, uint32_t *chosen,
              void *debug, const void *oracle, void *routes=nullptr) {
        require(!chain,"discard queued chain before serial stepping");
        require(!failed && pos < cap && token>=0 && token<int(V), "invalid token or position");
        require((record==nullptr)==(chosen==nullptr), "incomplete output buffers");
        require(!oracle || !edit, "isolated replay cannot be steered");
        Input host{token,pos,edit};
        gpu(cudaMemcpyAsync(in,&host,sizeof(host),cudaMemcpyHostToDevice,st));
        const bool predict=record!=nullptr;
        if(oracle) gpu(cudaMemcpyAsync(reference,oracle,Debug,cudaMemcpyHostToDevice,st));
        Byte *trace=routes ? arena.p+96*1024 : nullptr;
        if(!oracle && !routes && graphs[predict]) gpu(cudaGraphLaunch(graphs[predict],st));
        else forward(predict,oracle!=nullptr,trace);
        if(routes) gpu(cudaMemcpyAsync(routes,trace,Routes,cudaMemcpyDeviceToHost,st));
        if(debug) gpu(cudaMemcpyAsync(debug,states,Debug,cudaMemcpyDeviceToHost,st));
        if(predict) publish(request,step);
        gpu(cudaStreamSynchronize(st));
        if(predict) receive(request,step,record,chosen);
        ++pos;
        edit=0;
    }
};

extern "C" const char *ink_failure() { return failure.c_str(); }
extern "C" ink_decoder *ink_open(int fd,const ink_tensor *table,size_t n,int capacity,int graph) {
    try {
        auto d=std::make_unique<ink_decoder>();
        cudaDeviceProp p{};
        gpu(cudaGetDeviceProperties(&p,0));
        require(p.major==12 && p.minor==1 && p.integrated && p.canMapHostMemory, "expected a GB10");
        gpu(cudaSetDevice(0));
        d->load(fd,table,n);
        d->init(capacity,graph);
        return d.release();
    } catch(const std::exception& e) { failure=e.what(); return nullptr; }
}
extern "C" void ink_close(ink_decoder *d) { delete d; }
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
        require(d && d->timer && out,"decoder built without timing markers");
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
        require(!d->chain && !d->failed,"edits unavailable during queued decoding");
        if(pass) gpu(cudaMemcpy(d->delta,delta,H*sizeof(float),cudaMemcpyHostToDevice));
        d->edit=pass;
        return 0;
    } catch(const std::exception& e) { failure=e.what(); return -1; }
}
extern "C" int ink_step_routes(ink_decoder *d,int token,uint64_t request,uint64_t step,
                        void *record,uint32_t *selected,void *debug,const void *reference,void *routes) {
    try {
        require(d,"null decoder");
        d->step(token,request,step,record,selected,debug,reference,routes);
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
        return d->pair(a,b,request,step,records,tokens);
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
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
        require(d,"null decoder");
        d->discard();
        return 0;
    } catch(const std::exception& e) { if(d) d->abort_work(); failure=e.what(); return -1; }
}
