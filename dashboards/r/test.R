source("app.R")
stopifnot(nrow(ledger)==720, all(ledger$generation==ledger$consumed+ledger$exported))
testServer(server, {
  session$setInputs(site="All sites", days="30")
  stopifnot(nrow(series())==30, sum(series()$generation)==171339)
  session$setInputs(site="Harbor",days="7")
  stopifnot(sum(series()$generation)==15021,sum(series()$consumed)==9482,
            grepl("15,021",output$total),nzchar(output$recent))
})
