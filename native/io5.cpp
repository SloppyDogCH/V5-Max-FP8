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

// One request for a prefetched whole expert. Demand misses can start with
// gate/up while down is submitted to a separate OVERLAPPED event.
class Worker {
    HANDLE file=INVALID_HANDLE_VALUE;
    HANDLE event=nullptr;
    OVERLAPPED req={};
    DWORD length=0;
    DWORD status=0;
public:
    bool init(const wchar_t *path,bool direct){
        if(!direct)return false;
        file=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,nullptr,
            OPEN_EXISTING,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,nullptr);
        if(file==INVALID_HANDLE_VALUE)return false;
        event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        return event!=nullptr;
    }
    void start(const Task& t,int bank=-1){
        const auto skip=bank==1?sizes[0]:0;
        const auto pos=t.off[0]+skip;
        const auto addr=t.scratch+skip;
        length=bank==-1?3145728u:sizes[bank];
        if((pos&4095)||(addr&4095)||t.hit||t.dst[0]){status=ERROR_INVALID_PARAMETER;return;}
        req={};req.Offset=DWORD(pos);req.OffsetHigh=DWORD(pos>>32);req.hEvent=event;
        ResetEvent(event);status=0;
        if(!ReadFile(file,reinterpret_cast<void*>(addr),length,nullptr,&req)){
            DWORD e=GetLastError();if(e!=ERROR_IO_PENDING)status=e;
        }
    }
    DWORD finish(){
        if(status)return status;
        DWORD n=0;
        if(!GetOverlappedResult(file,&req,&n,TRUE))return GetLastError();
        return n==length?0:ERROR_HANDLE_EOF;
    }
    ~Worker(){
        if(event)CloseHandle(event);
        if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);
    }
};
struct Queue {
    Worker w[8]; int pending=0;
    int wait(){
        DWORD err=0;
        for(int i=0;i<pending;i++){auto e=w[i].finish();if(e)err=e;}
        pending=0;
        return int(err);
    }
    ~Queue(){wait();}
};
#define API extern "C" __declspec(dllexport)
