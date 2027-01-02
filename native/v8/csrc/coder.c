// One picture, compressed once, the most important first: it may be cut off anywhere.
//
// A 9/7 wavelet turns the picture into averages and differences at six sizes. Their values are sent bit by bit, the
// highest first. Every yes/no is guessed first, from tables learnt from films (coder.bin, learn_coder.py) and from the
// values around it that are known already; an arithmetic coder then spends the fewer bits the better the guess was. The
// guessing is done in whole numbers, so every computer guesses the same.
//
// Strong contrasts are sent a little less exactly than faint ones (POWER), so that calm parts keep their detail. The two
// colours are turned so that the first holds most of what there is; by how much is in the first byte.
//
// With -DLEARN it also counts, for learn_coder.py.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef V8_WIDTH
#define W V8_WIDTH
#define H (W*3/4)
#define BAND_PADDING 60000           // 640 x 480 takes 47808
#else
#define H 180
#define W 240
#define BAND_PADDING 24000
#endif
#define N (H*W+2*(H/2)*(W/2))
#define LEVELS 6
#define PLANES 13                    // bits of a value
#define inline_ static inline __attribute__((always_inline))
inline_ int least(int a,int b){ return a<b?a:b; }

// ---- the wavelet's bands. kind: 0 averages, 1 differences across, 2 down, 3 both; level 1 is the finest
enum { SIDE=8, EDGE=3, ROOM=N+BAND_PADDING }; // free places beside and above every band
typedef struct { int plane,level,kind,w,h; int px,row;      // place in the picture, and to the next line there
  int at,st;                                                // the same among the values
  float weight; int parent,cousins,cousin[4],kids,kid[8],live; } Band;
static Band B[64]; static int bands;
static const int PH[3]={H,H/2,H/2},PW[3]={W,W/2,W/2},PO[3]={0,H*W,H*W+(H/2)*(W/2)};
// how much a value counts: by level, those both across and down, the averages (brightness, colour), the second colour
#ifdef V8_WIDTH
static const float LUMA[LEVELS+1]={1,.53f,.85f,1.35f,1.47f,1.35f,1.1f};
#else
static const float LUMA[LEVELS+1]={1,.46f,.73f,1.23f,1.47f,1.35f,1.1f};
#endif
static const float CHROMA[LEVELS+1]={1,.88f,1.13f,1.34f,1.43f,1.6f,2.1f},BOTH[2][LEVELS+1]={{1,1,.8f,.75f,.8f,1,1},{1,1,1,.75f,1,1,1}},SECOND=.9f,POWER=.85f;
void setup(void){ memset(B,0,sizeof B); bands=0; int at=0;
 for(int c=0;c<3;c++) for(int l=0,L=LEVELS-(c>0);l<=L;l++){ int level=l==0?L:L-l+1,w=PW[c],h=PH[c],lw=w,lh=h; for(int k=0;k<level;k++){ w=lw;h=lh; lw=(lw+1)/2; lh=(lh+1)/2; }
  for(int o=l>0;o<(l?4:1);o++){ Band*b=&B[bands++]; *b=(Band){.plane=c,.level=level,.kind=o,.w=o&1?w-lw:lw,.h=o&2?h-lh:lh,.row=PW[c],.px=PO[c]+(o&2?lh*PW[c]:0)+(o&1?lw:0),.weight=(c?CHROMA:LUMA)[level]*(o==3?BOTH[c>0][level]:1)*(c==2?SECOND:1),.parent=-1}; b->st=b->w+SIDE; b->at=at+EDGE*b->st+SIDE; at+=(b->h+2*EDGE)*b->st; } }
 if(at+SIDE>ROOM) abort();
 for(int i=0;i<bands;i++){ Band*b=&B[i];
  if(b->kind) for(int j=0;j<bands;j++){ const Band*p=&B[j];
   if(p->plane==b->plane&&p->level==b->level+1&&p->kind==b->kind) b->parent=j;
   // the same place in the other directions sent before, and in the brightness or the other colour
   if(p->plane==b->plane&&p->level==b->level&&p->kind&&j<i) b->cousin[b->cousins++]=j; }
  if(b->plane) for(int j=0;j<bands;j++) if(B[j].plane==b->plane-1&&B[j].kind==b->kind&&B[j].level==b->level+(b->plane==1)) b->cousin[b->cousins++]=j; }
 for(int i=0;i<bands;i++){ const Band*b=&B[i]; for(int j=0;j<b->cousins;j++){ Band*p=&B[b->cousin[j]]; p->kid[p->kids++]=i; } if(b->parent>=0){ Band*p=&B[b->parent]; p->kid[p->kids++]=i|64; } } }

// what a value's size is guessed from: the sizes around it here, at the same place in the other directions, one level up,
// and in the brightness or the other colour; a learnt sum of up to MOST of them, eight at a time
enum { MOST=96, GROUPS=10, ROWS=40, SUMS=2*(LEVELS+1)*4*4, MUCH=24 };
typedef struct { int band,half,reach; } Look;
static Look LOOK[64][GROUPS]; static int looks[64]; static int16_t WEIGH[SUMS][ROWS][8];
static int have(int p,int l,int k){ for(int i=0;i<bands;i++) if(B[i].plane==p&&B[i].level==l&&B[i].kind==k) return i; return -1; }
static void look(int i,int band,int half,int reach){ if(band>=0) LOOK[i][looks[i]++]=(Look){band,half,reach}; }
static void looking(void){ for(int i=0;i<bands;i++){ const Band*b=&B[i]; looks[i]=0; look(i,i,0,2);
 if(b->kind){ for(int o=1;o<4;o++) if(o!=b->kind){ look(i,have(b->plane,b->level,o),0,1); } for(int o=1;o<4;o++) look(i,have(b->plane,b->level+1,o),1,1); look(i,have(b->plane,b->level,0),0,1); }
 if(b->plane) look(i,have(0,b->level+1,b->kind),0,1);
 if(b->plane==2) look(i,have(1,b->level,b->kind),0,1); } }
inline_ int which(const Band*b,int x,int y){ return (((b->plane>0)*(LEVELS+1)+b->level)*4+b->kind)*4+(y&1)*2+(x&1); }
#define ALL_AROUND for(int g=0;g<looks[z];g++){ const Look*l=&LOOK[z][g]; const Band*p=&B[l->band]; const int st=p->st,n=2*l->reach+1; const uint8_t*v=sizes+p->at+((y>>l->half)-l->reach)*st+(x>>l->half)-l->reach; for(int j=0;j<n;j++,row++,v+=st)
// What a value sees around it is kept up to date: one that appears or grows adds its share to all that look at it. There are
// far fewer of those than there are guesses.
// much: the learnt sum; near: the closest in its band; rest: one level up and the other directions; mask: which of the eight
// next to it are there
typedef struct { int16_t much,near,rest,mask; } See;
typedef struct { int band,half,reach,wide; See share[4][6][8]; } Reach;      // by where the source is (odd or even); half: the same for all
static See SEE[ROOM+16]; static Reach REACHES[64][16]; static int reaches[64];
static void rowed(void){ memset(reaches,0,sizeof reaches);
 for(int z=0;z<bands;z++){ int row=0; for(int g=0;g<looks[z];g++){ const Look*l=&LOOK[z][g]; const Band*b=&B[z],*s=&B[l->band]; const int R=l->reach,own=l->band==z; if(reaches[l->band]>=16) abort(); Reach*q=&REACHES[l->band][reaches[l->band]++]; memset(q,0,sizeof*q); q->band=z; q->half=l->half; q->reach=l->half?2*R:R; q->wide=l->half?4*R+2:2*R+1;
   const int other=!own&&!l->half&&(s->plane!=b->plane||(s->kind&&s->level==b->level&&l->band<z)),up=l->half&&s->kind==b->kind;
   for(int h=0;h<4;h++) for(int j=0;j<q->wide;j++) for(int i=0;i<q->wide;i++){ // target = source (twice that) - reach + (i,j); the source seen from there:
     int tx,ty,dx,dy; if(l->half){ tx=i&1; ty=j&1; dx=R-i/2; dy=R-j/2; } else { tx=((h&1)-R+i)&1; ty=((h>>1)-R+j)&1; dx=R-i; dy=R-j; }
     See*o=&q->share[h][j][i]; o->much=(int16_t)(WEIGH[which(b,tx,ty)][row+dy+R][dx+R]);
     if(own){ const int d=dx*dx+dy*dy; o->near=d==0||d>4?0:d==4?(dx&&dy?0:1):d==2?2:dy?(b->kind==1?6:b->kind==2?2:4):(b->kind==1?2:b->kind==2?6:4); static const int8_t bit[9]={0,1,2,3,-1,4,5,6,7}; if(d==1||d==2) o->mask=(int16_t)(1<<bit[(dy+1)*3+dx+1]); }
     if(up) o->rest=dx==0&&dy==0?6:dx*dx+dy*dy==1?1:0; if(other&&!dx&&!dy) o->rest=4; }
   row+=2*R+1; } } }
// the value of band z at (x,y) counts for d more; `new`: it was not there before
typedef int16_t Lanes __attribute__((vector_size(32),aligned(8),may_alias));
inline_ void grow(int z,int x,int y,int d,int new){ const int16_t e=(int16_t)d,m=(int16_t)new; const Lanes k={e,e,e,m,e,e,e,m,e,e,e,m,e,e,e,m}; const int h=(y&1)*2+(x&1);
 for(int g=0;g<reaches[z];g++){ const Reach*q=&REACHES[z][g]; Band*t=&B[q->band]; t->live=1; See*o=SEE+t->at+((y<<q->half)-q->reach)*t->st+(x<<q->half)-q->reach; const int two=q->wide>4;
  for(int j=0;j<q->wide;j++,o+=t->st){ *(Lanes*)o+=*(const Lanes*)q->share[h][j]*k; if(two) *(Lanes*)(o+4)+=*(const Lanes*)(q->share[h][j]+4)*k; } } }

static void lift(float*a,int n,int back,float*t){ static const float k[4]={-1.586134342f,-0.05298011854f,0.8829110762f,0.4435068522f}; const float K=1.149604398f; const int m=(n+1)/2; if(n<2) return;
 #define X(i) t[(i)<0?-(i):(i)>=n?2*(n-1)-(i):(i)]
 #define STEP(s,sign) for(int i=!(s&1);i<n;i+=2) t[i]+=sign*k[s]*(X(i-1)+X(i+1));
 if(!back){ memcpy(t,a,n*4); for(int s=0;s<4;s++) STEP(s,1) for(int i=0;i<n;i++) if(i&1) a[m+i/2]=t[i]/K; else a[i/2]=t[i]*K; }
 else { for(int i=0;i<n;i++) t[i]=i&1?a[m+i/2]*K:a[i/2]/K; for(int s=3;s>=0;s--) STEP(s,-1) memcpy(a,t,n*4); } }
// the same down all columns at once: each step is made on whole rows
static void lift_rows(float*p,int st,int w,int h,int back){ static float t[H*W]; static const float k[4]={-1.586134342f,-0.05298011854f,0.8829110762f,0.4435068522f}; const float K=1.149604398f; const int m=(h+1)/2; if(h<2) return;
 #define ROW(i) (t+(size_t)((i)<0?-(i):(i)>=h?2*(h-1)-(i):(i))*w)
 #define STEP_ROWS(s,sign) for(int i=!(s&1);i<h;i+=2){ float*restrict o=t+i*w; const float*a=ROW(i-1),*b=ROW(i+1); for(int x=0;x<w;x++) o[x]+=sign*k[s]*(a[x]+b[x]); }
 for(int i=0;i<h;i++){ const float*f=back?p+(i&1?m+i/2:i/2)*st:p+i*st; const float g=back?(i&1?K:1/K):1; float*restrict o=t+i*w; for(int x=0;x<w;x++) o[x]=f[x]*g; }
 if(!back) for(int s=0;s<4;s++) STEP_ROWS(s,1) else for(int s=3;s>=0;s--) STEP_ROWS(s,-1)
 for(int i=0;i<h;i++){ float*restrict o=back?p+i*st:p+(i&1?m+i/2:i/2)*st; const float g=back?1:(i&1?1/K:K); const float*f=t+i*w; for(int x=0;x<w;x++) o[x]=f[x]*g; } }
static void wave(float*p,int w,int h,int L,int back){ float t[W+H]; int ws[8]={w},hs[8]={h}; for(int i=1;i<=L;i++){ ws[i]=(ws[i-1]+1)/2; hs[i]=(hs[i-1]+1)/2; }
 for(int q=0;q<L;q++){ int i=back?L-1-q:q,a=ws[i],b=hs[i]; for(int z=0;z<2;z++) if((z==0)!=back) for(int y=0;y<b;y++) lift(p+y*w,a,back,t); else lift_rows(p,w,a,b,back); } }

// ---- arithmetic coder; chances of a 1, of 65536. `miss`: how much of `code` was beyond the last byte that is there.
typedef struct { uint8_t*b; int n,cap; uint64_t low; uint32_t rng; uint8_t cache; int64_t pend; uint32_t code,miss; int over; } RC;
static void shiftlow(RC*r){ if((uint32_t)r->low<0xFF000000u||r->low>>32){ int c=r->cache; while(r->pend){ if(r->n<r->cap) r->b[r->n]=(uint8_t)(c+(r->low>>32)); r->n++; c=0xFF; r->pend--; } r->cache=(uint8_t)(r->low>>24); } r->pend++; r->low=(uint32_t)(r->low<<8); }
inline_ int code(RC*r,int enc,int bit,uint32_t p1){
 uint32_t part=(uint32_t)(((uint64_t)r->rng*p1)>>16);
 if(enc){ if(bit) r->rng=part; else { r->low+=part; r->rng-=part; } while(r->rng<1u<<24){ r->rng<<=8; shiftlow(r); } if(r->n>=r->cap) r->over=1; return bit; }
 // what is missing could still turn this one over: the end
 if(r->miss&&(uint64_t)r->code+r->miss>=part&&r->code<part){ r->over=1; return 0; }
 bit=r->code<part; if(bit) r->rng=part; else { r->code-=part; r->rng-=part; }
 while(r->rng<1u<<24){ r->rng<<=8; r->miss<<=8; r->code<<=8; if(r->n<r->cap) r->code|=r->b[r->n++]; else r->miss|=255; } return bit; }

// ---- guesses: a chance for every situation a value can be in, and how much it has seen
#define KINDS (2*(LEVELS+1)*4*PLANES)         // colour or not, level, kind, which bit
enum { SA=10,SB=8, BY_SUM=KINDS*SA*SB, BY_SHAPE=KINDS*256, BY_SIDES=KINDS, REFINE=2*(LEVELS+1)*3*SA, SIGN=2*4*9*3, EMPTY=KINDS, PLACE=2*16, BY_MUCH=KINDS*MUCH, ALL=BY_SUM+BY_SHAPE+BY_SIDES+REFINE+SIGN+EMPTY+PLACE+BY_MUCH,
  AT_SHAPE=BY_SUM, AT_SIDES=AT_SHAPE+BY_SHAPE, AT_REFINE=AT_SIDES+BY_SIDES, AT_SIGN=AT_REFINE+REFINE, AT_EMPTY=AT_SIGN+SIGN, AT_PLACE=AT_EMPTY+EMPTY, AT_MUCH=AT_PLACE+PLACE, RUN=16, INPUTS=4, SETS=2*(LEVELS+1)*3 };
typedef struct { uint16_t p; uint8_t seen,none; } Guess;
static Guess G0[ALL],G[ALL]; static int32_t W0[SETS][INPUTS],WT[SETS][INPUTS];
static int16_t LOGIT[4096]; static uint16_t CHANCE[4096];      // ln(p/(1-p))*256 and back; part of the tables, so the same everywhere
static int32_t SLOWER[256];                                    // 1/(seen+1.5)
enum { LIMIT=60, SIGN_LIMIT=30, RATE=8, LIKELY=2500 };
#ifdef LEARN
static float count[2][ALL]; static int learning;               // 1: what sizes go with which, 2: count only, 3: with the tables so far
#define COUNTING (learning==1||learning==2)
#define COUNT(k) if(learning){ count[bit][k]++; }
#define ONLY if(COUNTING) return bit;
#define ENOUGH (COUNTING&&there()>3000)      // about as many as fit
static int there(void);
#define KEEP (learning==3)                   // the weights go on from picture to picture
#else
#define COUNTING 0
#define COUNT(k)
#define ONLY
#define ENOUGH 0
#define KEEP 0
#endif
inline_ void move(Guess*g,int bit,int limit){ int p=g->p,d=(bit?65535:0)-p; p+=(int)((int64_t)d*SLOWER[g->seen]>>16); g->p=p<24?24:p>65511?65511:p; g->seen+=g->seen<limit; }
inline_ int plain(RC*r,int enc,int bit,int k,int limit){ COUNT(k) ONLY bit=code(r,enc,bit,G[k].p); move(&G[k],bit,limit); return bit; }
// three guesses, weighed by how well each has done so far
inline_ int mixed(RC*r,int enc,int bit,int k0,int k1,int k2,int set){ COUNT(k0) COUNT(k1) COUNT(k2) ONLY
 Guess*a=&G[k0],*b=&G[k1],*c=&G[k2]; int32_t*w=WT[set]; const int s[INPUTS]={LOGIT[a->p>>4],LOGIT[b->p>>4],LOGIT[c->p>>4],256};
 int64_t x=0; for(int j=0;j<INPUTS;j++) x+=(int64_t)w[j]*s[j]; int d=(int)(x>>16)+2048; d=d<0?0:d>4095?4095:d; int p=CHANCE[d]; bit=code(r,enc,bit,p);
 int e=((bit<<16)-p)*RATE; for(int j=0;j<INPUTS;j++) w[j]+=(int32_t)(((int64_t)s[j]*e+(1<<19))>>20); move(a,bit,LIMIT); move(b,bit,LIMIT); move(c,bit,LIMIT); return bit; }

// ---- the values, with free places around every band
enum { THERE=1, DONE=2, NEAR=4, NEW=8 };                       // not 0; had its turn at this bit; something is around it; not 0 since this bit
static uint8_t state[ROOM+16],low[ROOM+16];                    // low: whole steps so far, no more than 6
static uint16_t mag[ROOM+16]; static int8_t sign[ROOM+16];
static uint16_t want[ROOM+16]; static uint8_t minus[ROOM+16];  // to be sent: steps of the last bit
static float VALUE[N];
#ifdef LEARN
static double (*AA)[MOST][MOST],(*BB)[MOST];                   // least squares: the sizes around, and the value's own
static void add(int z,int k,int x,int y,int own){ const uint8_t*sizes=low; float a[MOST]; int m=0,row=0; ALL_AROUND for(int i=0;i<n;i++) a[m++]=v[i]; } for(int i=0;i<m;i++) if(a[i]){ for(int j=0;j<m;j++) AA[k][i][j]+=a[i]*a[j]; BB[k][i]+=a[i]*own; } }
static void solve(void){ for(int z=0;z<bands;z++) for(int q=0;q<4;q++){ const int k=which(&B[z],q&1,q>>1); double(*a)[MOST]=AA[k],*b=BB[k],all=0; int n=0; if(B[z].plane==2) continue; for(int g=0;g<looks[z+(B[z].plane==1)*(have(2,B[z].level,B[z].kind)-z)];g++){ const int r=2*LOOK[z+(B[z].plane==1)*(have(2,B[z].level,B[z].kind)-z)][g].reach+1; n+=r*r; }
  for(int i=0;i<n;i++) all+=a[i][i]; for(int i=0;i<n;i++) a[i][i]+=all/n*.002+30;
  for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ double f=a[j][i]/a[i][i]; if(f){ for(int c=i;c<n;c++) a[j][c]-=f*a[i][c]; b[j]-=f*b[i]; } } for(int i=n-1;i>=0;i--){ for(int c=i+1;c<n;c++) b[i]-=a[i][c]*b[c]; b[i]/=a[i][i]; }
  int m=0,row=0; const int zz=B[z].plane==1?have(2,B[z].level,B[z].kind):z; memset(WEIGH[k],0,sizeof WEIGH[k]); for(int g=0;g<looks[zz];g++){ const int r=2*LOOK[zz][g].reach+1; for(int j=0;j<r;j++,row++) for(int i=0;i<r;i++) WEIGH[k][row][i]=(int16_t)lround(fmin(fmax(b[m++]*1024,-32767),32767)); } } }
static int there(void){ int n=0; for(int i=0;i<ROOM;i++) n+=state[i]&THERE; return n; }
#endif
static const uint8_t QA[41]={0,1,2,3,3,4,4,5,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9};
static const uint8_t QB[25]={0,1,1,2,2,3,3,4,4,4,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7};
// which way a new value points: by its neighbours, and by the brightness or the other colour at the same place
inline_ int points(const Band*b,int i,int x,int y){ const int8_t*s=sign+i; int st=b->st,h=s[-1]+s[1],v=s[-st]+s[st],c=1; h=h>0?2:h<0?0:1; v=v>0?2:v<0?0:1;
 if(b->plane){ const Band*p=&B[b->cousin[b->cousins-1]]; c=sign[p->at+least(y,p->h-1)*p->st+least(x,p->w-1)]+1; } return AT_SIGN+(((b->plane>1)*4+b->kind)*9+h*3+v)*3+c; }
// a value has appeared: all that look at it have something to look at from now on
static void mark(const Band*b,int x,int y){ uint8_t*m=state+b->at+y*b->st+x; for(int j=-2;j<=2;j++) for(int i=-2;i<=2;i++) m[j*b->st+i]|=NEAR;
 for(int z=0;z<b->kids;z++){ const Band*p=&B[b->kid[z]&63]; m=state+p->at;
  // the last value of a band also stands for what lies beyond it in a larger one
  int two=b->kid[z]>63,x0=two?2*x-2:x,y0=two?2*y-2:y,x1=two?2*x+3:x,y1=two?2*y+3:y; if(x==b->w-1) x1=p->w-1; if(y==b->h-1) y1=p->h-1; x0=x0<0?0:x0; y0=y0<0?0:y0; x1=least(x1,p->w-1); y1=least(y1,p->h-1);
  for(int j=y0;j<=y1;j++) for(int i=x0;i<=x1;i++) m[j*p->st+i]|=NEAR; } }

typedef struct { int i; uint8_t z,x,y; } Place; static Place HERE[N]; static int here;      // all that are there
typedef struct { const Band*b; int t,colour,kind,shift; } Turn;      // a band and the bit that is sent now
// Is value x of line y there now? -> 0 at the end of the bytes
inline_ int appears(RC*r,int enc,const Turn*u,int i,int x,int y,int probably,int known){ const Band*b=u->b; int bit=1; const int z=(int)(b-B);
 if(!known){ const int way=enc&&want[i]>>u->shift;
  if(state[i]&NEAR){ const See*a=&SEE[i]; const int sum=QA[least((a->near<0?0:a->near)>>1,40)],k=(u->kind*SA+sum)*SB+QB[least((a->rest<0?0:a->rest)>>1,24)];
   if(probably&&!COUNTING&&G0[k].p<LIKELY) return 1;
 #ifdef LEARN
   if(learning==1) add(z,which(b,x,y),x,y,least(want[i]>>u->shift,2));
 #endif
   int much=a->much; if(much<384) much=much<0?1:1+much/48; else { const int e=31-__builtin_clz(much/384); much=least(9+e*4+((much/384<<2>>e)&3),MUCH-1); }
   bit=mixed(r,enc,way,k,AT_SHAPE+u->kind*256+(a->mask&255),AT_MUCH+u->kind*MUCH+much,(u->colour*(LEVELS+1)+b->level)*3+(sum==0?0:sum<4?1:2)); }
  else { if(probably) return 1; bit=plain(r,enc,way,AT_SIDES+u->kind,LIMIT); }
  if(r->over) return 0; }
 state[i]|=DONE; if(!bit) return 1;
 int s=plain(r,enc,minus[i],points(b,i,x,y),SIGN_LIMIT); if(r->over&&!enc) return 0; mag[i]=1; low[i]=1; sign[i]=s?-1:1; state[i]|=THERE|NEW; HERE[here++]=(Place){i,(uint8_t)z,(uint8_t)x,(uint8_t)y}; grow(z,x,y,1,1); mark(b,x,y); return 1; }
// The next bit of one that is there.
inline_ int refine(RC*r,int enc,const Turn*u,int i,int x,int y){ const Band*b=u->b; const int a=QA[least((SEE[i].near<0?0:SEE[i].near)>>1,40)];
 const int bit=plain(r,enc,want[i]>>u->shift&1,AT_REFINE+((u->colour*(LEVELS+1)+b->level)*3+(mag[i]==2?0:mag[i]<8?1:2))*SA+a,LIMIT); if(r->over) return 0; mag[i]|=bit; { const int l=least(mag[i],6); if(l!=low[i]){ grow((int)(b-B),x,y,l-low[i],0); low[i]=l; } } state[i]|=DONE; return 1; }
// All values of a line whose turn it is, by their state (eight at a time).
#define THOSE(from,to,which) for(int x=from;x<to;x++){ uint64_t s; memcpy(&s,state+row+x,8); s=(which)&0x0101010101010101u; if(!s){ x+=7; continue; } x+=__builtin_ctzll(s)>>3; if(x>=to) break;
// One bit of all values, in three rounds: those that will probably appear now, those that are there, all others. Where
// nothing is around RUN of them in a line they are asked for together: is one there, and if so, which is the first?
inline_ int bitplane(RC*r,int enc,int t){
 #define LINES for(int z=0;z<bands;z++){ const Band*b=&B[z]; const int c=b->plane>0; const Turn u={b,t,c,((c*(LEVELS+1)+b->level)*4+b->kind)*PLANES+t,PLANES-1-t}; for(int y=0;y<b->h;y++){ const int row=b->at+y*b->st;
 LINES THOSE(0,b->w,s>>2&~s) if(!appears(r,enc,&u,row+x,x,y,1,0)) return 0; } } }
 LINES THOSE(0,b->w,s&~(s>>3)) if(!refine(r,enc,&u,row+x,x,y)) return 0; } } }
 LINES for(int from=0;from<b->w;from+=RUN){ const int to=least(from+RUN,b->w),n=to-from,i=row+from; int next=from; uint64_t s[2]; memcpy(s,state+i,16); if(n<=8){ s[1]=0; if(n<8) s[0]&=(1ull<<8*n)-1; } else if(n<16) s[1]&=(1ull<<8*(n-8))-1;
   if(!(s[0]|s[1])){ int first=0,node=1; if(enc) while(first<n&&!(want[i+first]>>u.shift)) first++;
    int some=plain(r,enc,first<n,AT_EMPTY+u.kind,LIMIT); if(r->over) return 0; if(!some) continue;
    for(int k=RUN/2;k;k>>=1) node=node*2+plain(r,enc,(first&k)>0,AT_PLACE+c*RUN+node,LIMIT);
    if(r->over||node-RUN>=n) return 0;
    next+=node-RUN; if(!appears(r,enc,&u,row+next,next,y,0,1)) return 0; next++; }
   THOSE(next,to,~(s|s>>1)) if(!appears(r,enc,&u,row+x,x,y,0,0)) return 0; } } } }
 return !ENOUGH; }
inline_ int run(RC*r,int enc){ memset(mag,0,sizeof mag); memset(low,0,sizeof low); memset(sign,0,sizeof sign); memset(state,0,sizeof state); memset(SEE,0,sizeof SEE); here=0; for(int z=0;z<bands;z++) B[z].live=0; memcpy(G,G0,sizeof G); if(!KEEP) memcpy(WT,W0,sizeof WT);
 for(int t=0;t<PLANES;t++){ for(int i=0;i<ROOM;i++) state[i]&=THERE|NEAR;
  for(int z=0;z<bands;z++) if(B[z].live){ See*a=SEE+B[z].at-EDGE*B[z].st-SIDE; const int n=(B[z].h+2*EDGE)*B[z].st; for(int i=0;i<n;i++){ a[i].much=(int16_t)(a[i].much*2); a[i].near=(int16_t)(a[i].near*2); a[i].rest=(int16_t)(a[i].rest*2); } }
  for(int j=0;j<here;j++){ const Place*p=&HERE[j]; const int i=p->i,o=low[i]; mag[i]=(uint16_t)(mag[i]<<1); low[i]=o>2?6:o*2; if(o>3) grow(p->z,p->x,p->y,6-2*o,0); } if(!bitplane(r,enc,t)) return t; } return PLANES; }

// Turn the colours by so many sixteenths of half a turn.
static void turn(float*c,int by){ const float a=(float)M_PI/16*by,co=cosf(a),si=sinf(a); for(int i=0;i<PO[2]-PO[1];i++){ float*p=c+i,*q=p+(PO[2]-PO[1]),b=*p,r=*q; *p=co*b+si*r; *q=co*r-si*b; } }
static int longest(const float*c){ const int n=PO[2]-PO[1]; double b=0,r=0,bb=0,rr=0,br=0; for(int i=0;i<n;i++){ const double x=c[i],y=c[i+n]; b+=x; r+=y; bb+=x*x; rr+=y*y; br+=x*y; }
 return (int)lround(.5*atan2(2*(br-b*r/n),(bb-b*b/n)-(rr-r*r/n))/M_PI*16)&15; }
// px: brightness, then colour at half size, middle 0. The first byte: how far the colours are turned, and the size of the
// first step.
void coder_pack(const float*px,uint8_t*out,int cap){ memcpy(VALUE,px,sizeof VALUE); const int by=longest(VALUE+PO[1]); turn(VALUE+PO[1],by); for(int c=0;c<3;c++) wave(VALUE+PO[c],PW[c],PH[c],LEVELS-(c>0),0);
 #define EACH for(const Band*b=B;b<B+bands;b++) for(int y=0;y<b->h;y++) for(int x=0,i=b->at+y*b->st,j=b->px+y*b->row;x<b->w;x++,i++,j++)
 float most=1; EACH { const float v=powf(fabsf(VALUE[j])*b->weight,POWER); minus[i]=VALUE[j]<0; VALUE[j]=v; most=fmaxf(most,v); } const int k=least((int)floorf(log2f(most)),15); const float fine=exp2f(PLANES-1-k); out[0]=by<<4|k; EACH want[i]=(uint16_t)fminf(VALUE[j]*fine,(1<<PLANES)-1);
 // the coder's own first byte is always 0 and is left out
 uint8_t*all=calloc(cap+16,1); RC r={.b=all,.cap=cap+8,.rng=~0u,.pend=1}; run(&r,1); for(int i=0;i<5;i++) shiftlow(&r); memcpy(out+1,all+1,cap-1); free(all); }
void coder_unpack(const uint8_t*in,int n,float*px){ const float base=exp2f(in[0]&15); RC r={.b=(uint8_t*)in+1,.cap=n-1,.rng=~0u}; for(int i=0;i<4;i++) r.code=r.code<<8|(r.n<r.cap?r.b[r.n++]:0); const int t=run(&r,0),last=least(t,PLANES-1);
 // a value lies a little below the middle of what it can still be
 EACH { const float m=mag[i]; px[j]=m>0?sign[i]*powf((m+(t==PLANES||state[i]&DONE?.48f:.96f))*base/(float)(1<<last),1/POWER)/b->weight:0; }
 for(int c=0;c<3;c++) wave(px+PO[c],PW[c],PH[c],LEVELS-(c>0),1); turn(px+PO[1],-(in[0]>>4)); }

int coder_tables(void*to,int put){ uint8_t*b=to; int n=0;
 #define PART(x) if(put) memcpy(x,b+n,sizeof x); else memcpy(b+n,x,sizeof x); n+=sizeof x;
 PART(G0) PART(LOGIT) PART(CHANCE) PART(W0) PART(WEIGH) return n; }
void coder_ready(const void*tables){ setup(); looking(); for(int i=0;i<256;i++) SLOWER[i]=131072/(2*i+3); if(tables) coder_tables((void*)tables,1); rowed(); }
#ifdef LEARN
void coder_learn(int on){ learning=on; memset(count,0,sizeof count); if(on==3){ memcpy(WT,W0,sizeof WT); return; } if(on==1){ AA=calloc(SUMS,sizeof*AA); BB=calloc(SUMS,sizeof*BB); return; }
 for(int i=0;i<4096;i++){ double p=(i+.5)/4096,s=log(p/(1-p))*256,q=65536/(1+exp(-(i-2048)/256.)); LOGIT[i]=(int16_t)lround(fmin(fmax(s,-2047),2047)); CHANCE[i]=(uint16_t)lround(fmin(fmax(q,24),65511)); }
 for(int i=0;i<SETS;i++) for(int j=0;j<INPUTS;j++) W0[i][j]=(int)(65536*(j==3?.1:j==2?.4:.3)); }
void coder_learnt(void){ if(learning==1){ solve(); free(AA); free(BB); learning=0; rowed(); return; } for(int k=0;k<ALL;k++){ float a=count[0][k],b=count[1][k],n=a+b; G0[k].p=(uint16_t)fminf(fmaxf((b+.4f)/(n+.8f)*65536,24),65511); G0[k].seen=(uint8_t)fminf(sqrtf(n)*.8f,60); } if(learning==3) memcpy(W0,WT,sizeof W0); learning=0; }
#endif
