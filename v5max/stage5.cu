// Fused byte loading, optional cache fill and E4M3FN -> BF16 using the original block scales.
__device__ __forceinline__ unsigned short bf(unsigned b,float scale){
    float v=__int_as_float(((b&128)<<24)|((b&127)<<20))*__int_as_float(0x7b800000);
    unsigned u=__float_as_uint(v*scale);
    return (u+0x7fff+((u>>16)&1))>>16;
}
extern "C" __global__ void stage_bf(
    const int *plan, const unsigned long long* raw, int mapped, int bank, int phase, unsigned *cached, float *sc, const unsigned *buf,
    const float *sh, unsigned *dst, int width, int words, int ns, const int* halted){
    if (*halted) return;
    int e=blockIdx.y, slot=plan[e*2], hit=plan[e*2+1];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=words || (phase==1 && hit>=8) || (phase==2 && hit<8)) return;
    // hit >= 0 indexes the bounded host staging area; -1 denotes a resident expert.
    int tile=(i/(width*32))*(width/128)+(i%(width/4))/32;
    int k=slot*words+i;
    unsigned v;
    float s;
    if(hit>=0){
        const unsigned* src = mapped ? (const unsigned*)raw[4*e+2*bank] : buf + hit*words;
        const float* scale = mapped ? (const float*)raw[4*e+2*bank+1] : sh + hit*ns;
        v=src[i]; s=scale[tile];
        if(slot>=0) {
#ifdef V5_SWAP
            ((unsigned*)src)[i]=cached[k];
#endif
            cached[k]=v;
            if(i<ns) sc[slot*ns+i]=scale[i];
        }
    }else{
        v=cached[k];
        s=sc[slot*ns+tile];
    }
    unsigned* p=dst+2*(e*words+i);
    p[0]=bf(v&255,s)|((unsigned)bf((v>>8)&255,s)<<16);
    p[1]=bf((v>>16)&255,s)|((unsigned)bf(v>>24,s)<<16);
}