# Run shiny::runApp("r") from dashboards.
library(shiny)
ledger <- read.csv("../solar.csv")
ledger$date <- as.Date(ledger$date)
daily <- function(site, n) {
  rows <- if (site == "All sites") ledger else ledger[ledger$site == site, ]
  result <- aggregate(cbind(generation, consumed, exported, cents) ~ date, rows, sum)
  tail(result[order(result$date), ], as.integer(n))
}
ui <- fluidPage(
  tags$style("body {max-width:1080px;margin:3rem auto;color:#17353c} .well{background:#eef6f5}"),
  titlePanel("Current / Solar production"),
  sidebarLayout(
    sidebarPanel(selectInput("site","Site",c("All sites",unique(ledger$site))),
      radioButtons("days","Days",c(7,30,90),selected=30),
      downloadButton("csv","Export daily totals"),hr(),p("Synthetic data. Energy in kWh, value in US cents.")),
    mainPanel(h3(textOutput("total")),plotOutput("chart",height="320px"),tableOutput("recent"))
  )
)
server <- function(input, output, session) {
  series <- reactive(daily(input$site,input$days))
  output$total <- renderText(sprintf("%s kWh generated",format(sum(series()$generation),big.mark=",")))
  output$chart <- renderPlot({
    x <- series()
    par(mar=c(3,4,2,1))
    plot(x$date,x$generation,type="l",col="#00786e",lwd=3,ylim=c(0,max(1,x$generation)*1.2),xlab="",ylab="kWh")
    lines(x$date,x$consumed,col="#6855c8",lwd=2,lty=2)
    legend("topleft",c("Generation","On-site use"),col=c("#00786e","#6855c8"),lty=1:2,lwd=2,horiz=TRUE,bty="n")
  })
  output$recent <- renderTable({x <- tail(series(),7); x$date <- as.character(x$date); x},digits=0)
  output$csv <- downloadHandler("daily.csv",function(file) write.csv(series(),file,row.names=FALSE))
}
shinyApp(ui,server)
