#include "fusion-check.h"
#include <cassert>
int main(){
    int a=0,b=1;
    pack_key k{&a,{&a,64,2048*64*4},2048,64};
    pack_span dst{&a,64+k.span.bytes,32};
    assert(k.allows(k,dst,false));
    assert(!k.allows(k,dst,true));
    assert(!k.allows(k,k.span,false));
    assert(!k.allows(k,{&a,dst.offset-1,32},false));
    assert(!k.allows(k,{&a,UINT64_MAX,1},false));
    auto stale=k;
    stale.node=&b;
    assert(!k.allows(stale,dst,false));
    stale=k; stale.columns=32;
    assert(!k.allows(stale,dst,false));
    stale=k; stale.span.offset=0;
    assert(!k.allows(stale,dst,false));
    stale=k; stale.span.buffer=&b;
    assert(!k.allows(stale,dst,false));
    assert(!pack_key{}.allows(k,dst,false));
}
