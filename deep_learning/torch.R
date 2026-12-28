library(torch)
torch_manual_seed(42)
x <- torch_randn(c(64, 8))
y <- x[,1,drop=FALSE] * x[,2,drop=FALSE]
net <- nn_sequential(nn_linear(8,16),nn_relu(),nn_linear(16,1))
optimizer <- optim_adam(net$parameters,lr=0.01)
before <- net(x)$detach()$clone()
for (i in 1:10) {
  optimizer$zero_grad()
  loss <- nnf_mse_loss(net(x), y)
  loss$backward()
  optimizer$step()
}
stopifnot(is.finite(loss$item()), (before-net(x))$abs()$sum()$item()>0)
print(loss$item())
