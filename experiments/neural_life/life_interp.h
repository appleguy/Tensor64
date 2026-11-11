/* Exact integer bilinear interpolation of four 8-bit macro-cell lights.
 * Algebraically equivalent to legacy two-stage (A*(256-fx)+B*fx)>>8.
 * Explicit positive numerators retain exact truncation semantics.
 */
#ifndef T64_NEURAL_LIFE_INTERP_H
#define T64_NEURAL_LIFE_INTERP_H
static inline int life_fast_light_interp(
        int a,int b,int c,int d,int fx,int fy){
    int upper=(a*256+(b-a)*fx)>>8;
    int lower=(c*256+(d-c)*fx)>>8;
    return (upper*(256-fy)+lower*fy)>>8;
}
#endif
