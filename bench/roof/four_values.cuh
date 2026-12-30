// Diagnostic code included in a private build of attention.cu.
// The eight independent FP32 sums and their reduction order are part of
// the reference. Each row contributes to the sum indexed by its low bits.
static thread_local int value_mode = 0;
static thread_local unsigned visit_idx = 0;
__device__ unsigned long long value_marks[48][3];

__global__ void value_mark(int visit, int field) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    value_marks[visit][field]=t;
}

// One 256-thread block per KV head. Cache the four-channel packet in
// registers and share it across all three queries. Reduce via shared memory.
template<bool Full, int Unroll>
__global__ void grouped_values(const int* position, Scratch* s, LaneCaches lanes) {
    int t=blockIdx.z, pos=position[t], n=count_at<Full>(pos);
    int begin=blockIdx.x*Chunk, end=min(n,begin+Chunk);
    if(begin>=end) return;
    int h=blockIdx.y*3, warp=threadIdx.x/32, lane=threadIdx.x%32;
    auto values=lanes.at(t)+History+lanes.rows*KVWidth+blockIdx.y*D;
    float acc[3][4]={};
    #pragma unroll Unroll
    for(int i=begin+warp; i<end; i+=Warps) {
        auto src=values+slot_at<Full>(pos+1-n,i)*KVWidth;
        uint2 packet=reinterpret_cast<const uint2*>(src)[lane];
        B x[4];
        memcpy(x,&packet,sizeof(packet));
        #pragma unroll
        for(int q=0;q<3;q++) {
            float p=s->logits[h+q][t*lanes.rows+i];
            #pragma unroll
            for(int j=0;j<4;j++) acc[q][j]+=float(x[j])*p;
        }
    }
    __shared__ __align__(16) float partial[3][Warps][D];
    #pragma unroll
    for(int q=0;q<3;q++)
        *reinterpret_cast<float4*>(&partial[q][warp][lane*4])=
            make_float4(acc[q][0],acc[q][1],acc[q][2],acc[q][3]);
    __syncthreads();
    for(int idx=threadIdx.x;idx<3*D;idx+=Threads) {
        float sum=0;
        #pragma unroll
        for(int w=0;w<Warps;w++) sum+=partial[idx/D][w][idx%D];
        s->parts[blockIdx.x+t*gridDim.x][h*D+idx]=sum;
    }
}

// Each thread owns one channel, including all eight partials. No inter-warp
// traffic. Stripes partitions the eight streams over cooperative warps.
template<bool Full, int Stripes>
__global__ void striped_values(const int* position, Scratch* s, LaneCaches lanes) {
    static_assert(Warps == 8 && Warps%Stripes==0);
    constexpr int N=Warps/Stripes;
    int t=blockIdx.z, pos=position[t], n=count_at<Full>(pos);
    int begin=blockIdx.x*Chunk, end=min(n,begin+Chunk);
    if(begin>=end) return;
    int h=blockIdx.y*3, channel=threadIdx.x%D, stripe=threadIdx.x/D;
    auto values=lanes.at(t)+History+lanes.rows*KVWidth+blockIdx.y*D+channel;
    float acc[3][N]={};
    #pragma unroll 1
    for(int row=begin+stripe*N;row<end;row+=Warps) {
        #pragma unroll
        for(int w=0;w<N;w++) {
            int i=row+w;
            if(i>=end) continue;
            float v=float(values[slot_at<Full>(pos+1-n,i)*KVWidth]);
            #pragma unroll
            for(int q=0;q<3;q++) acc[q][w]+=v*s->logits[h+q][t*lanes.rows+i];
        }
    }
    if constexpr (Stripes==1) {
        #pragma unroll
        for(int q=0;q<3;q++) {
            float sum=0;
            #pragma unroll
            for(int w=0;w<N;w++) sum+=acc[q][w];
            s->parts[blockIdx.x+t*gridDim.x][(h+q)*D+channel]=sum;
        }
    } else {
        __shared__ float tmp[3][Warps][D];
        #pragma unroll
        for(int q=0;q<3;q++) {
            #pragma unroll
            for(int w=0;w<N;w++) tmp[q][stripe*N+w][channel]=acc[q][w];
        }
        __syncthreads();
        for(int j=threadIdx.x;j<3*D;j+=blockDim.x) {
            float sum=0;
            #pragma unroll
            for(int w=0;w<Warps;w++) sum+=tmp[j/D][w][j%D];
            s->parts[blockIdx.x+t*gridDim.x][h*D+j]=sum;
        }
    }
}

template<bool Full>
void value_launch(dim3 grid, const int* pos, Scratch* s, LaneCaches group, cudaStream_t stream) {
    dim3 g(grid.x,KV,grid.z);
    int v=visit_idx++%48;
    if(value_mode<0) {
        value_mark<<<1,1,0,stream>>>(v,0);
        value_mark<<<1,1,0,stream>>>(v,1);
    }
    switch(std::abs(value_mode)) {
        case 2: grouped_values<Full,2><<<g,Threads,0,stream>>>(pos,s,group);break;
        case 3: striped_values<Full,1><<<g,D,0,stream>>>(pos,s,group);break;
        case 4: striped_values<Full,2><<<g,2*D,0,stream>>>(pos,s,group);break;
        case 5: striped_values<Full,4><<<g,4*D,0,stream>>>(pos,s,group);break;
        case 6: grouped_values<Full,4><<<g,Threads,0,stream>>>(pos,s,group);break;
        default: vector_mix<Full><<<grid,Threads,0,stream>>>(nullptr,pos,s,group);
    }
    if(value_mode<0) value_mark<<<1,1,0,stream>>>(v,2);
}
