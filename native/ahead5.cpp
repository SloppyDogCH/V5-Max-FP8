// Decode scheduler. Never changes an expert ID or an arithmetic weight.
#include "io5.cpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
using U=uint64_t;
constexpr int NL=40, NE=256, K=8;
constexpr U STRIDE=3*1048576;
struct Layer {
    int gpu[NE], ram[NE], owner[NE];
    double heat[NE]={};
    int last[NE]={}, step=0;
    double a[2][16]={}, b[2][16]={};
    int predicted[2][16]={}, count[2]={}, planned[6]={}, nplan=0, nfar=0;
    int lo=0,hi=0;
    U addr[4]={};
    // Allocate a new CPU slot. Eight actual choices are protected from eviction.
    int reserve(int e,int cap,const bool* used,int policy){
        if(ram[e]>=0)return ram[e];
        int s=-1;
        double minv=1e20;
        for(int j=0;j<cap;j++){
            int x=owner[j];
            if(x<0){s=j;break;}
            if(used[x]) continue;
            double v=last[x];
            if(policy) v+=min(50.0,heat[x]*3.);
            if(v<minv){s=j;minv=v;}
        }
        if(s<0)return -1;
        if(owner[s]>=0)ram[owner[s]]=-1;
        owner[s]=e;
        ram[e]=s;
        return s;
    }
    void forget(int e) {
        if(ram[e]>=0){owner[ram[e]]=-1;ram[e]=-1;}
    }
};
struct Counters {
    U layers,hits,mem,ssd,spec,used,demote,promote,dup,maxdup,waitns,specns,farSent,farUsed,asyncLayers,asyncFrames,hostns,downns,gateReads,downReads,signals;
};
struct Session {
    Layer L[NL];
    Queue io,down,future[3];
    int tune=0;
    int cut=0, signal=0;
    void *middle=nullptr; void *channel=nullptr;
    int farBudget=0,asyncMode=0,threshold=60,overlap=0;
    int cap=0,excl=1,policy=1,maxpref=1,limit=6,raw=0;
    U base=0, size=0, gpu_base=0, dst[4]={};
    Counters stats={};
    vector<uint8_t> trace;
    int expected=0;
    bool split=false;
    void *hot=nullptr;
    int collect(){
        auto begin=Clock::now();
        int err=io.wait();
        stats.waitns+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-begin).count();
        return err;
    }
    int collect_down(){
        auto t=Clock::now();
        int err=down.wait();
        stats.downns+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t).count();
        return err;
    }
    bool init(const wchar_t *path,const U *cfg){
        signal=int(cfg[175]);cut=int(cfg[176]);tune=int(cfg[177]);
        if(tune<0||tune>5)return false;
        if(!cfg[174]||!cfg[173]||!cfg[7]||!cfg[170])return false;
        if(cut<0||cut>2||signal<0||signal>1)return false;
        if(cut)for(auto& w:down.w)if(!w.init(path,true))return false;
        cap=(int)cfg[0];base=cfg[1];size=cfg[2];gpu_base=cfg[168];
        split=cfg[173]!=0;
        farBudget=int(cfg[169]); asyncMode=int(cfg[170]); threshold=int(cfg[171]); overlap=int(cfg[172]);
        if(farBudget<0||farBudget>3||threshold<0||threshold>100)return false;
        excl=int(cfg[3]);policy=int(cfg[4]);maxpref=int(cfg[5]);limit=int(cfg[6]);raw=int(cfg[7]);
        if((split&&!raw)||cap<8||cap>200||size<STRIDE*cap*NL||maxpref>3||maxpref<0||limit>16||limit<0)return false;
        for(int l=0;l<NL;l++){
            auto &z=L[l];
            for(int j=0;j<4;j++)z.addr[j]=cfg[8+4*l+j];
            for(int r=0;r<16;r++){
                double p=max(0.04,0.92-0.071*r);
                z.a[0][r]=p*12;z.b[0][r]=12;
                z.a[1][r]=max(0.03,0.80-0.073*r)*12;z.b[1][r]=12;
            }
        }
        for(auto& w:io.w)if(!w.init(path,cfg[174]!=0))return false;
        for(auto& q:future) for(int i=0;i<maxpref+farBudget;i++)if(!q.w[i].init(path,cfg[174]!=0))return false;
        trace.reserve(320*512);
        return true;
    }
    int seed(int layer, int lo,int hi,const int* gpu,const int* ram){
        if(layer<0||layer>=NL||lo<0||hi-lo<8||hi-lo>256)return -1;
        Layer &z=L[layer];z.lo=lo;z.hi=hi;
        for(int i=0;i<cap;i++)z.owner[i]=-1;
        bool seen[NE]={};
        for(int e=0;e<NE;e++){
            int g=gpu[e], m=ram[e];
            if(g!=-1 && (g<lo||g>=hi||seen[g-lo]))return -2;
            if(m!=-1 && (m<0||m>=cap||z.owner[m]>=0))return -3;
            if(g!=-1)seen[g-lo]=true;
            if(excl && g>=0)m=-1;
            z.gpu[e]=g;z.ram[e]=m;
            if(m>=0)z.owner[m]=e;
        }
        return 0;
    }
    Task task(int l,int e,int idx,int slot,bool hit,bool warm){
        Task t={};
        Layer &z=L[l];
        t.hit=hit;
        t.scratch=base+STRIDE*(l*cap+slot);
        for(int j=0;j<2;j++){
            t.off[j]=z.addr[2*j]+e*STRIDE;
            t.scales[j]=z.addr[2*j+1]+e*U(sb[j]);
            if(!warm&&!raw){
                t.dst[2*j]=dst[2*j]+idx*U(sizes[j]);
                t.dst[2*j+1]=dst[2*j+1]+idx*U(sb[j]);
            }
        }
        return t;
    }
    void predict(int layer,const int64_t *pred,int horizon){
        const int budget=horizon?farBudget:maxpref;
        if(!budget||layer>=NL||limit==0)return;
        auto& z=L[layer];
        auto& q=future[layer%3];
        z.count[horizon]=limit;
        bool keep[NE]={};
        for(int i=0;i<z.nplan;++i)keep[z.planned[i]]=true;
        double prob[16]={};
        for(int r=0;r<limit;r++){
            int e=int(pred[r]);z.predicted[horizon][r]=e;
            if(z.gpu[e]>=0||z.ram[e]>=0)continue;
            const double empirical=z.a[horizon][r]/z.b[horizon][r];
            const double prior=horizon?max(.03,.80-.073*r):max(.06,.92-.071*r);
            prob[r]=.75*empirical+.25*prior+min(.07,z.heat[e]*.018);
        }
        for(int i=0;i<budget;i++){
            int rank=int(max_element(prob,prob+limit)-prob);
            double floor=horizon?(threshold*.01+.055*i):(i==0?.56:.68);
            if(tune==5)floor+=.07;
            if(prob[rank]<floor||prob[rank]<=0)break;
            prob[rank]=0;
            int e=z.predicted[horizon][rank];
            int slot=z.reserve(e,cap,keep,policy);
            if(slot<0)break;
            keep[e]=true;
            z.last[e]=z.step-(horizon?26:18);
            z.planned[z.nplan++]=e;
            q.w[q.pending++].start(task(layer,e,0,slot,false,true));
            ++stats.spec;
            if(horizon){++stats.farSent;++z.nfar;}
        }
    }
    void issue(int layer,const int64_t* route){
        if(layer+1<NL)predict(layer+1,route+8,0);
        if(farBudget && layer+2<NL)predict(layer+2,route+24,1);
    }
    int tick(int layer,const int64_t* route,int* plan,U *pointers,const U* targets){
        if(layer!=expected || layer<0||layer>=NL)return -10;
        Layer &z=L[layer];bool used[NE]={};
        for(int i=0;i<K;i++){
            int e=int(route[i]);
            if(e<0||e>=NE||used[e])return -11;
            used[e]=true;trace.push_back(uint8_t(e));
        }
        if(layer<NL-1 && maxpref)for(int i=0;i<limit;i++)if(route[8+i]<0||route[8+i]>=NE)return -12;
        if(layer<NL-2&&farBudget)for(int i=0;i<limit;i++)if(route[24+i]<0||route[24+i]>=NE)return -15;
        for(int j=0;j<4;j++) dst[j]=targets[j];
        ++stats.layers;++z.step;
        for(double& x:z.heat)x*=.9945994235;
        for(int i=0;i<K;i++){int e=int(route[i]); z.heat[e]+=1.;z.last[e]=z.step;}
        for(int h=0;h<2;h++){
            for(int i=0;i<z.count[h];i++){
                z.a[h][i]=z.a[h][i]*.985+used[z.predicted[h][i]];
                z.b[h][i]=z.b[h][i]*.985+1.;
            }
            z.count[h]=0;
        }
        auto& pending=future[layer%3];
        if(pending.pending!=z.nplan)return -16;
        for(int i=0;i<z.nplan;i++){
            if(used[z.planned[i]]){++stats.used;if(i<z.nfar)++stats.farUsed;}
        }
        if(pending.pending){
            auto begin=Clock::now();
            int err=pending.wait();
            stats.specns+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-begin).count();
            if(err)return err;
        }
        z.nplan=z.nfar=0;
        Task pendingDown[8]; int downCount=0;
        int n=0;
        for(int i=0;i<K;i++){
            int e=int(route[i]);
            if(z.gpu[e]>=0) {
                plan[2*i]=z.gpu[e];plan[2*i+1]=-1;++stats.hits;
                continue;
            }
            bool hit=z.ram[e]>=0;
            int slot=z.reserve(e,cap,used,policy);
            if(slot<0||slot>=cap)return -13;
            if(hit)++stats.mem;else ++stats.ssd;
            Task t=task(layer,e,n,slot,hit,false);
            if(!hit){
                if(cut){
                    io.w[io.pending++].start(t,0);
                    pendingDown[downCount++]=t;
                    ++stats.gateReads;
                }else io.w[io.pending++].start(t);
            }
            if(raw) for(int j=0;j<2;j++){
                pointers[4*i+2*j]=gpu_base+(t.scratch-base)+j*U(sizes[0]);
                pointers[4*i+2*j+1]=t.scales[j];
            }
            plan[2*i]=-1;plan[2*i+1]=n++ + (split && !hit ? 8:0);
        }
        if(cut==2&&overlap)issue(layer,route);
        for(int j=0;j<downCount;j++){
            down.w[down.pending++].start(pendingDown[j],1);
            ++stats.downReads;
        }
        if(cut!=2&&overlap)issue(layer,route);
        // A routed resident is never overwritten in the same step.
        for(int i=0;i<K;i++){
            if(plan[2*i+1]<0)continue;
            int e=int(route[i]),victim=-1;
            double best=1e20;
            for(int k=0;k<NE;k++)if(z.gpu[k]>=0&&!used[k]&&z.heat[k]<best){
                best=z.heat[k];victim=k;
            }
            if(victim<0)continue;
            double margin=tune==1||tune==3?2.5:(tune==4?1.25:0.45);
            if(excl && z.heat[e]<best+margin)continue;
            int g=z.gpu[victim];z.gpu[victim]=-1;z.gpu[e]=g;
            if(tune>=2){
                // The GPU copies the displaced bytes to the private host-cache slot
                // as it consumes the promoted expert. Scales are indexed separately.
                int slot=z.ram[e];
                if(slot<0||z.ram[victim]>=0)return -96;
                z.ram[e]=-1;
                z.owner[slot]=victim;
                z.ram[victim]=slot;
            }else if(excl) z.forget(e);
            plan[2*i]=g;++stats.promote;++stats.demote;
        }
        int d=0;
        for(int e=0;e<NE;e++)d+=(z.gpu[e]>=0&&z.ram[e]>=0);
        stats.dup+=d;stats.maxdup=max<U>(stats.maxdup,d);
        if(excl&&d>0)return -14;
        if(!split){
            int err=collect();
            if(err)return err;
        }
        if(!overlap)issue(layer,route);
        expected=(layer+1)%NL;
        return 0;
    }
};
API Session* start_scheduler(const wchar_t* path,const U* cfg){
    Session* q=nullptr;
    try{q=new Session;if(!q->init(path,cfg)){delete q;return nullptr;}return q;}
    catch(...){delete q;return nullptr;}
}
API int start_layer(Session* s,int l,int a,int b,const int* g,const int* m){return s->seed(l,a,b,g,m);}
API int decide(Session* s,int l,const int64_t* r,int *plan,U* p,const U* targets){
    try{return s->tick(l,r,plan,p,targets);}catch(...){return -19;}
}
API int finish_scheduler(Session* s,int* gpu,int* ram,Counters* counters,uint8_t* buffer,size_t length){
    if(s->expected||s->io.pending||s->down.pending||s->future[0].pending||s->future[1].pending||s->future[2].pending||length<s->trace.size())return -20;
    for(int l=0;l<NL;l++){
        std::memcpy(gpu+l*NE,s->L[l].gpu,NE*sizeof(int));
        std::memcpy(ram+l*NE,s->L[l].ram,NE*sizeof(int));
    }
    *counters=s->stats;
    int n=int(s->trace.size());
    std::memcpy(buffer,s->trace.data(),n);
    s->stats={};s->trace.clear();
    return n;
}
API void stop_scheduler(Session* s){delete s;}