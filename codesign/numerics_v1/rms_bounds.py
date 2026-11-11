"""Conservative real-arithmetic component bounds for the RMS512 candidate."""
import math

N = 512
# Error against q_i*sqrt(N)/sqrt(T) from floor-sqrt, multiplier rounding,
# and final Q16 nearest rounding, using |q_i| <= sqrt(T), T>=1.
INTEGER_ROUNDING_BOUND = math.sqrt(N)/65535 + 1/(2*65535*65536) + 2**-17


def rms512_bound(codes, epsilon_sum):
    """L-infinity error in *unweighted* normalized values, real arithmetic.

    Preconditions: scale s>0; each original x_i/s is rounded nearest to its
    code with no clipping; epsilon_sum is nearest integer to 512*epsilon/s²;
    epsilon>=0. Both rounding errors are <=1/2. The output is the integer
    candidate in qat_candidate.h divided by 2^16. F32 error, rounding of scale
    and epsilon construction, and weight quantization/multiplication excluded.
    """
    q=tuple(codes)
    if len(q)!=N or any(type(x) is not int or not -2047<=x<=2047 for x in q):
        raise ValueError('512 signed-11 codes required')
    if type(epsilon_sum) is not int or not 0<=epsilon_sum<=0x7fffffff:
        raise ValueError('invalid epsilon correction')
    total=sum(x*x for x in q)+epsilon_sum
    if total==0:
        # Candidate emits zero; any real normalized coordinate is <=sqrt(N).
        return math.sqrt(N)
    perturb=math.sqrt(N/4 + 0.5) # ||(u,sqrt(delta))-(q,sqrt(e))||_2
    absolute=2*math.sqrt(N)*perturb/math.sqrt(total) + INTEGER_ROUNDING_BOUND
    return min(absolute,2*math.sqrt(N)+INTEGER_ROUNDING_BOUND)
