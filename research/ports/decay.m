h = 1/100;
u = cumprod(repmat(1-h,1,100));
assert(abs(u(end)-exp(-1))<0.003);
disp(u(end))
