#define _GNU_SOURCE
#include "sme-iq.c"
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>

extern void ggml_cpu_init(void);
extern void quantize_row_q8_0_ref(const float*,void*,int64_t);
extern void quantize_row_iq4_nl_ref(const float*,void*,int64_t);
enum {Tiles=96,K=1536,Threads=4};
static uint8_t w[Tiles][32*K/32*18],x[32*K/32*34];
static float out[Tiles][32][32],ref[Tiles][32][32];
static pthread_barrier_t start,finish;
static atomic_int next;
static int mode,cores[Threads],capacity[Threads],counts[Threads];
static double now(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1e6+ts.tv_nsec*.001;
}
static void *worker(void *data){
    int id=*(int *)data;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(cores[id],&cpus);
    assert(!pthread_setaffinity_np(pthread_self(),sizeof cpus,&cpus));
    assert(sched_getcpu()==cores[id] && x2_available());
    int before=0,total=0;
    for(int i=0;i<Threads;i++){
        if(i<id)before+=capacity[i];
        total+=capacity[i];
    }
    for(;;){
        pthread_barrier_wait(&start);
        if(mode<0)return NULL;
        int lo=Tiles*id/Threads,hi=Tiles*(id+1)/Threads;
        if(mode==1){
            lo=(Tiles*before+total/2)/total;
            hi=(Tiles*(before+capacity[id])+total/2)/total;
        }
        int done=0;
        for(;;){
            int j=mode==2?atomic_fetch_add_explicit(&next,1,memory_order_relaxed):lo++;
            if(j>=(mode==2?Tiles:hi))break;
            iq_tile(w[j],x,K/256,0,1,out[j]);
            done++;
        }
        counts[id]=done;
        pthread_barrier_wait(&finish);
    }
}
int main(int argc,char **argv){
    assert(argc==10);
    int rounds=atoi(argv[1]);
    assert(rounds>=1 && rounds<=15000);
    ggml_cpu_init();
    srand(115);
    float a[32*K];
    for(int j=0;j<32*K;j++)a[j]=(rand()%509-254)/151.f;
    quantize_row_q8_0_ref(a,x,32*K);
    for(int t=0;t<Tiles;t++){
        for(int j=0;j<32*K;j++)a[j]=(rand()%509-254)/201.f;
        quantize_row_iq4_nl_ref(a,w[t],32*K);
    }
    assert(!pthread_barrier_init(&start,NULL,Threads+1));
    assert(!pthread_barrier_init(&finish,NULL,Threads+1));
    int ids[Threads];
    pthread_t threads[Threads];
    for(int i=0;i<Threads;i++){
        cores[i]=atoi(argv[2+i]);
        capacity[i]=atoi(argv[6+i]);
        assert(cores[i]>=0 && cores[i]<CPU_SETSIZE && capacity[i]>0 && capacity[i]<=1024);
        ids[i]=i;
    }
    for(int i=0;i<Threads;i++)assert(!pthread_create(threads+i,NULL,worker,ids+i));
    puts("round,mode,us,tiles0,tiles1,tiles2,tiles3");
    for(int i=-1;i<rounds;i++)for(int p=0;p<3;p++){
        mode=i<0?p:(i/2+(i%2?2-p:p))%3;
        atomic_store(&next,0);
        memset(out,255,sizeof out);
        double begin=now();
        pthread_barrier_wait(&start);
        pthread_barrier_wait(&finish);
        double elapsed=now()-begin;
        assert(counts[0]+counts[1]+counts[2]+counts[3]==Tiles);
        if(i<0 && p==0){
            for(int j=0;j<Tiles;j++)for(int r=0;r<32;r++)for(int c=0;c<32;c++)assert(isfinite(out[j][r][c]));
            memcpy(ref,out,sizeof out);
        }
        assert(!memcmp(ref,out,sizeof out));
        if(i>=0)printf("%d,%d,%.3f,%d,%d,%d,%d\n",i,mode,elapsed,counts[0],counts[1],counts[2],counts[3]);
    }
    mode=-1;
    pthread_barrier_wait(&start);
    for(int i=0;i<Threads;i++)assert(!pthread_join(threads[i],NULL));
}
