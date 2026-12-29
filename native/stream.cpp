// A single aligned request covers gate/up and down for the same expert.
// One fixed slot per native worker, one in-flight group per queue.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstring>
#include <thread>
#include <atomic>
#include <new>
#include <string>

struct Task {
    uint64_t dst[4];
    uint64_t off[2];
    uint64_t scales[2];
    uint64_t scratch;
    uint64_t hit;
};
static constexpr DWORD sizes[]={2097152,1048576};
static constexpr DWORD sb[]={512,256};
class Worker {
    HANDLE go=nullptr, done=nullptr, file=INVALID_HANDLE_VALUE;
    HANDLE ev[1]={};
    std::thread thread;
    std::atomic<bool> quitting{false};
    Task task={};
    DWORD error=0;
    DWORD serve(){
        constexpr DWORD length=3*1048576;
        if((task.off[0]&4095)||(task.scratch&4095)||task.off[1]!=task.off[0]+sizes[0])return ERROR_INVALID_PARAMETER;
        if(!task.hit){
            OVERLAPPED ov={};
            ov.Offset=DWORD(task.off[0]);
            ov.OffsetHigh=DWORD(task.off[0]>>32);
            ov.hEvent=ev[0];
            ResetEvent(ov.hEvent);
            if(!ReadFile(file,reinterpret_cast<void*>(task.scratch),length,nullptr,&ov)){
                DWORD e=GetLastError();
                if(e!=ERROR_IO_PENDING)return e;
            }
            DWORD got=0;
            if(!GetOverlappedResult(file,&ov,&got,TRUE))return GetLastError();
            if(got!=length)return ERROR_HANDLE_EOF;
        }
        if(task.dst[0])for(int j=0;j<2;j++){
            std::memcpy(reinterpret_cast<void*>(task.dst[j*2]),reinterpret_cast<const void*>(task.scratch+j*sizes[0]),sizes[j]);
            std::memcpy(reinterpret_cast<void*>(task.dst[j*2+1]),reinterpret_cast<const void*>(task.scales[j]),sb[j]);
        }
        return 0;
    }
public:
    bool init(const wchar_t* path){
        file=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,nullptr);
        if(file==INVALID_HANDLE_VALUE)return false;
        go=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        done=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        for(auto& e:ev)e=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if(!go||!done||!ev[0])return false;
        thread=std::thread([this]{
            for(;;){
                WaitForSingleObject(go,INFINITE);
                if(quitting.load())return;
                error=serve();
                SetEvent(done);
            }
        });
        return true;
    }
    void start(const Task& t){task=t;SetEvent(go);}
    DWORD finish(){WaitForSingleObject(done,INFINITE);return error;}
    ~Worker(){
        if(thread.joinable()){quitting.store(true);SetEvent(go);thread.join();}
        for(auto e:ev)if(e)CloseHandle(e);
        if(go)CloseHandle(go);
        if(done)CloseHandle(done);
        if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);
    }
};
struct Queue {
    Worker w[8]; int pending=0;
    int wait(){
        DWORD error=0;
        for(int i=0;i<pending;i++) {auto e=w[i].finish();if(e)error=e;}
        pending=0;
        return int(error);
    }
    ~Queue(){wait();}
};
#define API extern "C" __declspec(dllexport)
API Queue* stream_open(const wchar_t* path){
    Queue* q=nullptr;
    try {
        q=new Queue;
        for(auto& w:q->w) if(!w.init(path)){delete q;return nullptr;}
        return q;
    }catch(...){delete q;return nullptr;}
}
API int stream_begin(Queue* q, Task* tasks, int n){
    if(!q||q->pending||n<1||n>8)return ERROR_INVALID_PARAMETER;
    for(int i=0;i<n;i++)q->w[i].start(tasks[i]);
    q->pending=n;
    return 0;
}
API int stream_end(Queue* q){return q->wait();}
API void stream_close(Queue* q){delete q;}
