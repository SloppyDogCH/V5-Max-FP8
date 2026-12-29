#include "ahead5.cpp"
#include <cuda.h>
#include <intrin.h>

struct Work {
    Session* s;
    const int64_t* route;
    int* plan;
    U* ptrs;
    const U* target;
    int64_t* gathered;
    int error=0;
    int resolve(int l){
        if(error)return error;
        error=decide(s,l,route,plan,ptrs,target);
        if(!error && gathered)for(int i=0;i<8;i++){
            int tag=plan[i*2+1];
            gathered[i]=tag>=0?(tag&7):0;
            plan[i*2+1]=(tag>=8?2:int(tag>=0));
        }
        return error;
    }
    int gate(){
        int e=s->collect();
        if(e)error=e;
        return error;
    }
    int down(){
        int e=s->collect_down();
        if(e)error=e;
        return error;
    }
    void poison(){
        // No downstream CPU address is used when a queued read fails.
        for(int i=0;i<8;i++){
            plan[2*i]=0;plan[2*i+1]=gathered?0:-1;
            if(gathered)gathered[i]=0;
        }
    }
};
struct Stage { Work *work; int layer; int action; };
static void CUDA_CB notify(void *p){
    Stage& v=*static_cast<Stage*>(p);
    Work& a=*v.work;
    auto t=Clock::now();
    if(v.action==0){if(a.resolve(v.layer))a.poison();a.s->stats.asyncLayers++;}
    else if(v.action==1)a.gate();
    else a.down();
    a.s->stats.hostns+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t).count();
}

// Separate cache lines for GPU and host writers. Only the CUDA stream reads
// plan and ptrs; only the resident service thread publishes them.
struct Channel {
    volatile LONG* box;
    HANDLE go=nullptr,done=nullptr;
    std::thread worker;
    Work* batch=nullptr;
    std::atomic<bool> quitting{false};
    static LONG load(volatile LONG *p){LONG v=*p; _ReadBarrier(); return v;}
    void publish(int slot,LONG v){InterlockedExchange(box+slot,v);}
    void fail(int code){
        batch->error=code;
        publish(80,1);
    }
    void run(){
        for(int layer=0;layer<40;layer++){
            auto deadline=Clock::now()+chrono::milliseconds(1200);
            for(unsigned n=0;load(box+16)!=layer+1;n++){
                if((n&2047)==0){
                    if(load(box+80)||Clock::now()>deadline){fail(-50);return;}
                    if(n && (n&65535)==0)SwitchToThread();
                }
                YieldProcessor();
            }
            if(load(box+80)){fail(-51);return;}
            auto begin=Clock::now();
            if(int err=batch->resolve(layer)){fail(err);return;}
            publish(32,layer+1);
            if(int err=batch->gate()){fail(err);return;}
            publish(48,layer+1);
            if(batch->s->cut){
                if(int err=batch->down()){fail(err);return;}
                publish(64,layer+1);
            }
            ++batch->s->stats.asyncLayers;
            ++batch->s->stats.signals;
            batch->s->stats.hostns+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-begin).count();
        }
    }
    bool init(volatile LONG* p){
        box=p;
        go=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        done=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        if(!go||!done)return false;
        worker=std::thread([this]{
            for(;;){
                WaitForSingleObject(go,INFINITE);
                if(quitting.load())return;
                run();SetEvent(done);
            }
        });
        return true;
    }
    void begin(Work* work){
        batch=work;
        for(int i=16;i<=80;i+=16)publish(i,0);
        publish(0,1);
        SetEvent(go);
    }
    int join(bool cancel){
        if(cancel)publish(80,1);
        WaitForSingleObject(done,INFINITE);
        publish(0,0);
        return load(box+80)?-52:0;
    }
    ~Channel(){
        if(worker.joinable()){quitting.store(true);SetEvent(go);worker.join();}
        if(go)CloseHandle(go);if(done)CloseHandle(done);
    }
};
API int open_channel(Session* s,volatile LONG *box){
    Channel* ch=nullptr;
    try{ch=new Channel;if(!ch->init(box)){delete ch;return -53;}s->channel=ch;return 0;}
    catch(...){delete ch;return -54;}
}
API void close_channel(Session* s){delete static_cast<Channel*>(s->channel);s->channel=nullptr;}
API void set_ready_graph(Session* s,CUgraphExec g){s->hot=g;}
API void set_middle_graph(Session* s,CUgraphExec g){s->middle=g;}

// Per-layer fallback for graph warmup and a missing dense graph.
API int routed_launch(Session* s,int l,const int64_t *route,int *plan,U *ptrs,const U *target,
                      CUstream stream,CUgraphExec graph,int64_t *gathered,U *elapsed){
    auto begin=Clock::now();
    auto st=cuStreamSynchronize(stream);
    *elapsed+=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-begin).count();
    if(st!=CUDA_SUCCESS)return 20000+int(st);
    Work w{s,route,plan,ptrs,target,gathered};
    if(w.resolve(l))return w.error;
    st=cuGraphLaunch((CUgraphExec)s->hot,stream);
    if(st!=CUDA_SUCCESS)return 80000+int(st);
    if(w.gate())return w.error;
    if(s->cut){
        st=cuGraphLaunch((CUgraphExec)s->middle,stream);
        if(st!=CUDA_SUCCESS)return 81000+int(st);
        if(w.down())return w.error;
    }
    st=cuGraphLaunch(graph,stream);
    return st==CUDA_SUCCESS?0:30000+int(st);
}

API int frame_launch(Session* s,const int64_t *route,int *plan,U *ptrs,const U *dest,
                     CUstream stream,CUgraphExec *graphs,CUgraphExec expert,int64_t *gathered,U *elapsed){
    Stage stages[40][3];
    Work w{s,route,plan,ptrs,dest,gathered};
    Channel* ch=static_cast<Channel*>(s->channel);
    if(!s->hot||(s->cut&&!s->middle)||((ch!=nullptr)!=(s->signal!=0)))return -55;
    if(ch)ch->begin(&w);
    int result=0;
    for(int l=0;l<40&&!result;l++){
        auto st=cuGraphLaunch(graphs[l],stream);
        if(st!=CUDA_SUCCESS){result=40000+int(st);break;}
        CUgraphExec jobs[3]={(CUgraphExec)s->hot,s->cut?(CUgraphExec)s->middle:expert,expert};
        for(int a=0;a<2+(s->cut!=0);a++){
            if(!ch){
                stages[l][a]={&w,l,a};
                st=cuLaunchHostFunc(stream,notify,&stages[l][a]);
                if(st!=CUDA_SUCCESS){result=60000+int(st);break;}
            }
            st=cuGraphLaunch(jobs[a],stream);
            if(st!=CUDA_SUCCESS){result=70000+int(st);break;}
        }
    }
    auto st=cuStreamSynchronize(stream);
    int comm=ch?ch->join(result||st!=CUDA_SUCCESS):0;
    if(st!=CUDA_SUCCESS)return 50000+int(st);
    if(w.error)return w.error;
    if(comm)return comm;
    if(!result)++s->stats.asyncFrames;
    return result;
}