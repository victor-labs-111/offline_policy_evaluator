# notes

## IPS is unbiased (if the logger has support)

logged: x ~ D, a ~ pi0(.|x), r ~ R(x, a). target pi.

E[ pi(a|x)/pi0(a|x) * r ]
 = E_x sum_a pi0(a|x) * pi(a|x)/pi0(a|x) * E[r|x,a]
 = E_x sum_a pi(a|x) q(x,a)
 = V(pi)

the cancellation needs pi0(a|x) > 0 wherever pi(a|x) > 0. if pi0(a|x) = 0 for
some a the target likes, that term just never shows up in the logs -> IPS
underestimates by sum over those a of pi(a|x) q(x,a). you can't see this from
the logged rows at all.

## SNIPS

E[w] = sum_a pi0 * pi/pi0 = 1, so dividing by mean(w) instead of 1 is
"free" in expectation. biased for finite n (ratio of two means) but
consistent, and invariant to multiplying all weights by a constant. usually
lower variance because a few huge w inflate numerator and denominator
together.

## clipping

w_M = min(w, M). E[w_M r] = V(pi) - E[(w - M)+ r] <= V(pi) when r >= 0, so
clipping can only bias downwards (for nonnegative rewards). trade: less
variance from the big weights, some bias. M = inf is plain IPS.

## ESS

(sum w)^2 / sum w^2. = n if all weights equal, = 1 if one weight carries
everything. rough "how many on-policy samples is this worth".
