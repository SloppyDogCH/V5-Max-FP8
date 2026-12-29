// E4M3FN expert GEMV for SM86. The inner products keep the reference lane mapping,
// 128x128 FP32 scales, instruction order within each group, and XOR warp reduction.
#define WARPS 4
#define NROWS 2
__device__ __forceinline__ float cvt(unsigned b){
    return __int_as_float(((b&128u)<<24)|((b&127u)<<20))*__int_as_float(0x7b800000);
}
__device__ __forceinline__ float dot4(unsigned bits,float4 v){
    return cvt(bits&255u)*v.x+cvt((bits>>8)&255u)*v.y+cvt((bits>>16)&255u)*v.z+cvt(bits>>24)*v.w;
}
extern "C" __global__ void route_table(const int* plan,const unsigned long long* raw,
                                       int* slots,unsigned long long* addr,const int* halted){
    if(*halted)return;
    int i=threadIdx.x;
    if(i<16)slots[i]=plan[i];
    if(i<32)addr[i]=raw[i];
}
extern "C" __global__ void vector_moe(const float* x,int input_rows,const long long* ids,
                     const int* plan,unsigned char* slot_w,float* slot_s,
                     const unsigned long long* addr,int bank,int phase,float* y,int N,int K,
                     const int* halted){
    if(*halted)return;
    const int e=blockIdx.y, source=plan[2*e+1];
    if ((phase==1&&source==2)||(phase==2&&source!=2))return;
    const int slot=plan[2*e], fill=source&&slot>=0;
    const int start=blockIdx.x*(WARPS*NROWS), lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int sc=K/128, count=sc*(N/128), offset=(start/128)*sc;
    const unsigned char* w=source?(const unsigned char*)addr[4*e+2*bank]:slot_w+(long long)slot*N*K;
    const float* s=source?(const float*)addr[4*e+2*bank+1]:slot_s+slot*count;
    const float4* in=(const float4*)(x+(input_rows==1?0:e*K));
    extern __shared__ float4 sx[];
    __shared__ float scales[16];
    for(int i=threadIdx.x;i<K/4;i+=blockDim.x)sx[i]=in[i];
    if(threadIdx.x<sc){
        float v=s[offset+threadIdx.x];
        scales[threadIdx.x]=v;
        if(fill&&!(start%128))slot_s[slot*count+offset+threadIdx.x]=v;
    }
    __syncthreads();
    float sums[NROWS]={0.0f};
    for(int v=lane;v<K/16;v+=32){
        const float4 a=sx[4*v],b=sx[4*v+1],c=sx[4*v+2],d=sx[4*v+3];
        #pragma unroll
        for(int r=0;r<NROWS;r++){
            int n=start+warp*NROWS+r;
            const uint4 q=((const uint4*)(w+n*K))[v];
            if(fill){
                uint4* dest=(uint4*)(slot_w+((long long)slot*N+n)*K);
#ifdef V5_SWAP
                ((uint4*)(w+n*K))[v]=dest[v];
#endif
                dest[v]=q;
            }
            float t=0.0f;
            t+=dot4(q.x,a); t+=dot4(q.y,b); t+=dot4(q.z,c); t+=dot4(q.w,d);
            sums[r]+=t*scales[v/8];
        }
    }
    #pragma unroll
    for(int r=0;r<NROWS;r++){
        float acc=sums[r];
        #pragma unroll
        for(int off=16;off>0;off>>=1)acc+=__shfl_xor_sync(0xffffffffu,acc,off);
        if(!lane)y[e*N+start+warp*NROWS+r]=acc;
    }
}