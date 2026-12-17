/* Triangle separation bounds for translated/rotated assemblies, in metres.
   Bounds are affirmative only: zero means further review is necessary. */
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct {double x,y,z;} V;
typedef struct {int i,j,k;} F;
typedef struct {V lo,hi; int left,right;} N;
typedef struct {const V *v; const F *f; int *ids; N *nodes; int used,cap;} Tree;
typedef struct {V a,b,c,lo,hi;} Tri;
static V lo3(V a,V b){return(V){a.x<b.x?a.x:b.x,a.y<b.y?a.y:b.y,a.z<b.z?a.z:b.z};}
static V hi3(V a,V b){return(V){a.x>b.x?a.x:b.x,a.y>b.y?a.y:b.y,a.z>b.z?a.z:b.z};}
static V sub(V a,V b){return(V){a.x-b.x,a.y-b.y,a.z-b.z};}
static V add(V a,V b){return(V){a.x+b.x,a.y+b.y,a.z+b.z};}
static V mul(V a,double f){return(V){a.x*f,a.y*f,a.z*f};}
static V cross(V a,V b){return(V){a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static double axis(V p,int k){return k==0?p.x:k==1?p.y:p.z;}
static Tri tri(V a,V b,V c){return(Tri){a,b,c,lo3(lo3(a,b),c),hi3(hi3(a,b),c)};}
static Tri load(const Tree *t,int i){
    F f=t->f[t->ids[i]];return tri(t->v[f.i],t->v[f.j],t->v[f.k]);
}
static int build(Tree *t,int first,int end,int depth){
    if(t->used>=t->cap)return -1;
    int id=t->used++;N *n=&t->nodes[id];
    Tri b=load(t,first);V l=b.lo,h=b.hi;
    for(int i=first+1;i<end;i++){Tri p=load(t,i);l=lo3(l,p.lo);h=hi3(h,p.hi);}
    n->lo=l;n->hi=h;
    if(end-first<=8){n->left=-first-1;n->right=end;return id;}
    V d=sub(h,l);int k=d.x>d.y?0:1;if(d.z>axis(d,k))k=2;
    double split=1.5*(axis(l,k)+axis(h,k));
    int j=first;
    if(depth<40)for(int i=first;i<end;i++){
        F p=t->f[t->ids[i]];
        if(axis(t->v[p.i],k)+axis(t->v[p.j],k)+axis(t->v[p.k],k)<split){
            int v=t->ids[i];t->ids[i]=t->ids[j];t->ids[j++]=v;
        }
    }
    if(j==first||j==end)j=first+(end-first)/2;
    int a=build(t,first,j,depth+1);if(a<0)return -1;
    int b2=build(t,j,end,depth+1);if(b2<0)return -1;
    n->left=a;n->right=b2;return id;
}
API int setup(Tree *t,int nf) {
    t->used=0;
    for(int i=0;i<nf;i++)t->ids[i]=i;
    return build(t,0,nf,0)==0?t->used:-1;
}
static V transform(V a,const double *t){
    return(V){t[0]*a.x+t[1]*a.y+t[2]*a.z+t[3],t[4]*a.x+t[5]*a.y+t[6]*a.z+t[7],t[8]*a.x+t[9]*a.y+t[10]*a.z+t[11]};
}
static V radius(V a,const double *t){
    return(V){fabs(t[0])*a.x+fabs(t[1])*a.y+fabs(t[2])*a.z,fabs(t[4])*a.x+fabs(t[5])*a.y+fabs(t[6])*a.z,fabs(t[8])*a.x+fabs(t[9])*a.y+fabs(t[10])*a.z};
}
static int apart(V a,V b,V c,V d,double gap){
    return a.x>d.x+gap||c.x>b.x+gap||a.y>d.y+gap||c.y>b.y+gap||a.z>d.z+gap||c.z>b.z+gap;
}
static double low(double a,double b,double c){return a<b?(a<c?a:c):(b<c?b:c);}
static double high(double a,double b,double c){return a>b?(a>c?a:c):(b>c?b:c);}
static int sep(const Tri *a,const Tri *b,V v,double g2){
    double s=dot(v,v);
    if(s<1.e-45)return 0;
    double p=dot(a->a,v),q=dot(a->b,v),r=dot(a->c,v);
    double x=dot(b->a,v),y=dot(b->b,v),z=dot(b->c,v);
    double d=low(p,q,r)-high(x,y,z);
    if(d<=0.)d=low(x,y,z)-high(p,q,r);
    return d>0. && d*d>g2*s;
}
static int separate(const Tri *a,const Tri *b,double g2){
    V e[3]={sub(a->b,a->a),sub(a->c,a->b),sub(a->a,a->c)};
    V f[3]={sub(b->b,b->a),sub(b->c,b->b),sub(b->a,b->c)};
    V u=cross(e[0],e[1]),v=cross(f[0],f[1]);
    if(sep(a,b,u,g2)||sep(a,b,v,g2))return 1;
    for(int i=0;i<3;i++){
        if(sep(a,b,cross(e[i],u),g2)||sep(a,b,cross(f[i],v),g2))return 1;
        for(int j=0;j<3;j++)if(sep(a,b,cross(e[i],f[j]),g2))return 1;
    }
    V X[3]={a->a,a->b,a->c},Y[3]={b->a,b->b,b->c};
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        V w=sub(X[i],Y[j]);
        if(sep(a,b,w,g2)||sep(a,b,cross(e[i],cross(w,e[i])),g2)||
           sep(a,b,cross(f[j],cross(w,f[j])),g2))return 1;
    }
    return 0;
}
static int pair(const Tree *a,int i,const Tree *b,int j,const double *t,double m,int *hit){
    const N *p=a->nodes+i,*q=b->nodes+j;
    V mid=transform(mul(add(p->lo,p->hi),.5),t),r=radius(mul(sub(p->hi,p->lo),.5),t);
    V l=sub(mid,r),h=add(mid,r);
    if(apart(l,h,q->lo,q->hi,m))return 1;
    V d=sub(q->hi,q->lo);
    /* Project the stationary box on the moving link's local axes, too. */
    V center=mul(add(q->hi,q->lo),.5);
    V w=sub(center,mid),h0=mul(d,.5),v=mul(sub(p->hi,p->lo),.5);
    for(int k=0;k<3;k++){
        V col={t[k],t[k+4],t[k+8]};
        double rad=fabs(col.x)*h0.x+fabs(col.y)*h0.y+fabs(col.z)*h0.z;
        if(fabs(dot(w,col))>axis(v,k)+rad+m)return 1;
    }
    if(p->left>=0 && (q->left<0 || 4.*dot(r,r)>dot(d,d))){
        return pair(a,p->left,b,j,t,m,hit)&&pair(a,p->right,b,j,t,m,hit);
    }
    if(q->left>=0)return pair(a,i,b,q->left,t,m,hit)&&pair(a,i,b,q->right,t,m,hit);
    for(int k=-p->left-1;k<p->right;k++){
        Tri x=load(a,k);
        Tri y=tri(transform(x.a,t),transform(x.b,t),transform(x.c,t));
        if(apart(y.lo,y.hi,q->lo,q->hi,m))continue;
        for(int z=-q->left-1;z<q->right;z++){
            Tri w=load(b,z);
            if(!apart(y.lo,y.hi,w.lo,w.hi,m)&&!separate(&y,&w,m*m)){
                hit[0]=a->ids[k];hit[1]=b->ids[z];return 0;
            }
        }
    }
    return 1;
}
API int separated(const Tree *a,const Tree *b,const double *t,double margin,int *hit){
    return pair(a,0,b,0,t,margin+1.e-9,hit);
}
API int node_bytes(void){return sizeof(N);}
