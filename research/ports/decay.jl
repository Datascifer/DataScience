h = 1/100
u = accumulate(*, fill(1-h,100))
@assert abs(last(u)-exp(-1)) < 0.003
println(last(u))
