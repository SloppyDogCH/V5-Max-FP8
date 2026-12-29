// Single-thread GPU notifications. No CUDA API calls from the I/O worker.
// Running in the same stream as the projections orders signal -> use -> reuse.
__device__ __forceinline__ unsigned rd(unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void wr(unsigned* p,unsigned value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p),"r"(value) : "memory");
}
__device__ __forceinline__ unsigned long long stamp(){
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
extern "C" __global__ void post_route(unsigned* box,int* halted,int layer) {
    if(threadIdx.x || *halted || !rd(box)) return;
    wr(box+16,layer+1);
}
extern "C" __global__ void await_stage(unsigned* box,int* halted,int phase) {
    if(threadIdx.x || *halted || !rd(box)) return;
    const unsigned step=rd(box+16);
    // Bound each wait to 400 ms, including transient NVMe or host scheduling stalls.
    const unsigned long long start=stamp();
    unsigned* p=box+phase*16+16;
    while(rd(p)!=step){
        if(rd(box+80) || stamp()-start>400000000ULL){
            *halted=1;
            wr(box+80,1);
            return;
        }
        __nanosleep(300);
    }
    __threadfence_system();
}