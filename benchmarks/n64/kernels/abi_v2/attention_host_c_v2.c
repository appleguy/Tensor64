/* Experimental HOST-only grouped-query attention, not an RSP oracle. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Caller supplies disjoint, correctly sized arrays. On error out is unchanged. */
int attention_host_c(const double *q, const double *k, const double *v,
                     const int64_t *qp, const int64_t *kp,
                     size_t h, size_t hk, size_t nq, size_t nk, size_t d,
                     double *out) {
    if (!q || !k || !v || !qp || !kp || !out || !h || !hk || !nq || !nk || !d || h % hk)
        return -1;
    if (h > SIZE_MAX / nq || h*nq > SIZE_MAX / d || h*nq*d > SIZE_MAX / sizeof(double) ||
        hk > SIZE_MAX / nk || hk*nk > SIZE_MAX / d || hk*nk*d > SIZE_MAX / sizeof(double) ||
        nk > SIZE_MAX / sizeof(double)) return -1;
    for (size_t i=0; i<nk; ++i) if (kp[i] < 0 || (i && kp[i-1] >= kp[i])) return -1;
    for (size_t i=0; i<nq; ++i) if (qp[i] < 0) return -1;
    for (size_t i=0; i<h*nq*d; ++i) if (!isfinite(q[i])) return -1;
    for (size_t i=0; i<hk*nk*d; ++i) if (!isfinite(k[i]) || !isfinite(v[i])) return -1;
    double *tmp = malloc(h*nq*d*sizeof(*tmp)), *scores = malloc(nk*sizeof(*scores));
    if (!tmp || !scores) { free(tmp); free(scores); return -1; }
    for (size_t a=0; a<h; ++a) for (size_t b=0; b<nq; ++b) {
        size_t kh = a/(h/hk), visible=0;
        while (visible<nk && kp[visible]<=qp[b]) ++visible;
        if (!visible) goto fail;
        double maxscore = -INFINITY;
        for (size_t j=0; j<visible; ++j) {
            double s=0;
            for (size_t c=0; c<d; ++c) s += q[(a*nq+b)*d+c]*k[(kh*nk+j)*d+c];
            s /= sqrt((double)d);
            if (!isfinite(s)) goto fail;
            scores[j]=s;
            if (s>maxscore) maxscore=s;
        }
        double denom=0;
        for (size_t j=0; j<visible; ++j) { scores[j]=exp(scores[j]-maxscore); denom+=scores[j]; }
        for (size_t c=0; c<d; ++c) {
            double s=0;
            for (size_t j=0; j<visible; ++j) s += scores[j]*v[(kh*nk+j)*d+c];
            s /= denom;
            if (!isfinite(s)) goto fail;
            tmp[(a*nq+b)*d+c]=s;
        }
    }
    for (size_t i=0; i<h*nq*d; ++i) out[i]=tmp[i];
    free(tmp); free(scores); return 0;
fail:
    free(tmp); free(scores); return -1;
}
