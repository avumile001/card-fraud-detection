# Step 7: analyse what the fraud model caught and missed. Uses BASE R ONLY (no packages to install).
# Outputs: reports/r_analysis.md and charts in reports/figures/

path <- "data/predictions.csv"
if (!file.exists(path)) stop("Cannot find data/predictions.csv. Set the working directory to the project folder, and run src/train_models.py first.")
dir.create("reports/figures", recursive = TRUE, showWarnings = FALSE)

d <- read.csv(path, stringsAsFactors = FALSE)
d$timestamp <- as.POSIXct(d$timestamp, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
d$month <- format(d$timestamp, "%Y-%m")
d$outcome <- ifelse(d$is_fraud == 1 & d$flagged == 1, "Caught fraud",
             ifelse(d$is_fraud == 1 & d$flagged == 0, "Missed fraud",
             ifelse(d$is_fraud == 0 & d$flagged == 1, "False alarm", "Correct normal")))
d$night   <- as.numeric(d$hour < 6)
d$foreign <- as.numeric(d$country != "ZA")
d$online  <- as.numeric(d$channel == "online")
fraud  <- d[d$is_fraud == 1, ]
normal <- d[d$is_fraud == 0, ]

md_table <- function(df) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  rows <- apply(df, 1, function(r) paste0("| ", paste(trimws(r), collapse = " | "), " |"))
  c(paste0("| ", paste(names(df), collapse = " | "), " |"),
    paste0("|", paste(rep("---", ncol(df)), collapse = "|"), "|"), rows)
}

# 1. Outcomes
tab <- table(d$outcome)
caught <- tab[["Caught fraud"]]; missed <- tab[["Missed fraud"]]; alarms <- tab[["False alarm"]]
precision <- caught / (caught + alarms)
recall    <- caught / (caught + missed)
outcomes  <- data.frame(outcome = names(tab), transactions = as.vector(tab))

# 2. Charts (base graphics)
thr <- min(d$score[d$flagged == 1])
png("reports/figures/score_distribution.png", width = 1000, height = 450, res = 110)
par(mfrow = c(1, 2))
hist(normal$score, breaks = 40, col = "grey70", main = "Normal transactions", xlab = "Fraud score", ylab = "Transactions")
abline(v = thr, lty = 2, lwd = 2)
hist(fraud$score, breaks = 40, col = "tomato", main = "Fraud transactions", xlab = "Fraud score", ylab = "Transactions")
abline(v = thr, lty = 2, lwd = 2)
dev.off()

by_hour <- table(factor(fraud$outcome, levels = c("Caught fraud", "Missed fraud")), factor(fraud$hour, levels = 0:23))
png("reports/figures/fraud_by_hour.png", width = 1000, height = 450, res = 110)
barplot(by_hour, col = c("steelblue", "tomato"), legend.text = TRUE, args.legend = list(x = "topright"),
        main = "Fraud by hour of day", xlab = "Hour (0 to 23)", ylab = "Fraud transactions")
dev.off()

png("reports/figures/amount_vs_usual.png", width = 800, height = 450, res = 110)
boxplot(amount_ratio ~ outcome, data = fraud, ylim = c(0, 12), col = c("steelblue", "tomato"),
        main = "Amount compared with the customer's usual spend", xlab = "", ylab = "Times the usual amount")
dev.off()

# 3. Recall by month
by_month <- aggregate(flagged ~ month, data = fraud, FUN = mean)
by_month$fraud_cases <- as.vector(table(fraud$month))
by_month$flagged <- round(by_month$flagged, 2)
names(by_month) <- c("month", "recall", "fraud cases")

# 4. Profile of caught vs missed fraud
profile <- aggregate(cbind(night, foreign, online, amount_ratio, amount) ~ outcome, data = fraud, FUN = mean)
profile[, 2:4] <- round(100 * profile[, 2:4])
profile[, 5:6] <- round(profile[, 5:6], 1)
names(profile) <- c("outcome", "night %", "foreign %", "online %", "amount vs usual (x)", "avg amount (R)")
test <- wilcox.test(amount_ratio ~ outcome, data = fraud, exact = FALSE)

# 5. False alarms by category
alarm_rate <- aggregate(flagged ~ merchant_category, data = normal, FUN = mean)
alarm_rate$flagged <- round(100 * alarm_rate$flagged, 1)
alarm_rate <- alarm_rate[order(-alarm_rate$flagged), ]
names(alarm_rate) <- c("merchant category", "% of normal transactions flagged")

# 6. Money
money <- aggregate(amount ~ outcome, data = fraud, FUN = sum)
money$amount <- round(money$amount)
names(money) <- c("outcome", "total rand")
share_caught <- round(100 * money[["total rand"]][money$outcome == "Caught fraud"] / sum(money[["total rand"]]))

p_text <- if (test$p.value < 0.05) "small, so caught and missed fraud differ in size" else
  "not small, so the size of the amount does not separate caught fraud from missed fraud"

report <- c(
  "# Card Fraud Detection: What the Model Caught and Missed", "",
  sprintf("**Data:** %d transactions from the test months (May and June 2026), %d of them fraud. **All data is synthetic**, generated with fraud rules written by the author, so the results show how the method behaves, not how it would perform on real fraud. The model is a random forest trained on January to March, with its alert threshold chosen on April.", nrow(d), sum(d$is_fraud)), "",
  "## 1. How did the model do?", "", md_table(outcomes), "",
  sprintf("Of everything the model flagged, %d%% was really fraud (precision). It caught %d%% of all fraud (recall) and missed %d cases.", round(100 * precision), round(100 * recall), missed), "",
  "## 2. How good are the scores?", "", "![Score distribution](figures/score_distribution.png)", "",
  "Normal transactions pile up at low scores. Fraud is spread out, and fraud to the left of the dashed line is what the model misses.", "",
  "## 3. When do the misses happen?", "", md_table(by_month), "", "![Fraud by hour](figures/fraud_by_hour.png)", "",
  "## 4. What do missed frauds look like?", "", md_table(profile), "", "![Amount vs usual](figures/amount_vs_usual.png)", "",
  sprintf("A Wilcoxon rank-sum test on the amount relative to the customer's usual spend gives p = %s. That is %s. What does separate them is time and country: %d%% of caught fraud happened at night and %d%% was foreign, compared with %d%% and %d%% of missed fraud.",
          signif(test$p.value, 2), p_text, profile[["night %"]][1], profile[["foreign %"]][1], profile[["night %"]][2], profile[["foreign %"]][2]), "",
  "## 5. Where do false alarms come from?", "", md_table(alarm_rate), "",
  "## 6. What was the money impact?", "", md_table(money), "",
  sprintf("By value, %d%% of fraud rand was caught, compared with %d%% of fraud cases caught.", share_caught, round(100 * recall)), "",
  "## 7. Findings and recommendations", "",
  "The text in this section is the author's reading of the results above.", "",
  sprintf("1. The model beats a simple \"flag amounts over R5,000\" rule by a wide margin (see reports/metrics.json), but it still misses %d%% of fraud.", round(100 * (1 - recall))),
  "2. Misses are not random. Missed fraud is mostly daytime and local (see section 4), so it looks like ordinary spending. This matches the fraud style change built into the data from May, although this file cannot prove that cause.",
  sprintf("3. Recall was %s in %s and %s in %s, so within the test period the model did not get worse over time. This file only holds the test months, so it cannot show how recall changed compared with earlier months.", by_month$recall[1], by_month$month[1], by_month$recall[2], by_month$month[2]),
  "4. Next steps if this were real: add merchant and device history features, retrain on a regular schedule, track recall monthly, and agree the alert threshold with the fraud team, because the balance between false alarms and missed fraud is a business decision.", "",
  "## Limitations", "",
  "- Synthetic data with rules written by the author, so real-world performance is unknown.",
  sprintf("- Small test set (%d fraud cases), so percentages can move between data versions.", sum(d$is_fraud)),
  "- One model and one threshold were analysed in depth.", "",
  "*Analysis done in base R (no packages).*"
)
writeLines(report, "reports/r_analysis.md")

# ---- Also write a self-contained HTML version (charts embedded, opens in any browser) ----
b64 <- function(file) {                      # base R has no base64 tool, so this is done by hand
  bytes <- readBin(file, "raw", file.size(file))
  pad <- (3 - length(bytes) %% 3) %% 3
  m <- matrix(c(as.integer(bytes), rep(0L, pad)), nrow = 3)
  idx <- cbind(bitwShiftR(m[1, ], 2),
               bitwOr(bitwShiftL(bitwAnd(m[1, ], 3L), 4), bitwShiftR(m[2, ], 4)),
               bitwOr(bitwShiftL(bitwAnd(m[2, ], 15L), 2), bitwShiftR(m[3, ], 6)),
               bitwAnd(m[3, ], 63L))
  chars <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "")[[1]]
  out <- chars[t(idx) + 1]
  if (pad > 0) out[(length(out) - pad + 1):length(out)] <- "="
  paste(out, collapse = "")
}
inline <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub("\\*\\*(.+?)\\*\\*", "<b>\\1</b>", x, perl = TRUE)
  gsub("(?<![\\w*])\\*([^*]+)\\*(?![\\w*])", "<i>\\1</i>", x, perl = TRUE)
}
md_to_html <- function(lines) {
  out <- character(0); i <- 1; n <- length(lines)
  while (i <= n) {
    l <- lines[i]
    if (grepl("^# ", l)) out <- c(out, paste0("<h1>", inline(sub("^# ", "", l)), "</h1>"))
    else if (grepl("^## ", l)) out <- c(out, paste0("<h2>", inline(sub("^## ", "", l)), "</h2>"))
    else if (grepl("^!\\[", l)) {
      file <- file.path("reports/figures", basename(sub(".*\\((.*)\\)$", "\\1", l)))
      out <- c(out, paste0('<img src="data:image/png;base64,', b64(file), '" alt="chart">'))
    } else if (grepl("^\\|", l)) {
      j <- i; while (j <= n && grepl("^\\|", lines[j])) j <- j + 1
      cells <- lapply(lines[i:(j - 1)], function(r) trimws(strsplit(sub("^\\|", "", sub("\\|$", "", r)), "|", fixed = TRUE)[[1]]))
      out <- c(out, "<table>", paste0("<tr>", paste0("<th>", unlist(cells[[1]]), "</th>", collapse = ""), "</tr>"))
      for (r in cells[-(1:2)]) out <- c(out, paste0("<tr>", paste0("<td>", r, "</td>", collapse = ""), "</tr>"))
      out <- c(out, "</table>"); i <- j - 1
    } else if (grepl("^[0-9]+\\. ", l) || grepl("^- ", l)) {
      tag <- if (grepl("^-", l)) "ul" else "ol"
      pat <- if (tag == "ul") "^- " else "^[0-9]+\\. "
      j <- i; items <- character(0)
      while (j <= n && grepl(pat, lines[j])) { items <- c(items, paste0("<li>", inline(sub(pat, "", lines[j])), "</li>")); j <- j + 1 }
      out <- c(out, paste0("<", tag, ">"), items, paste0("</", tag, ">")); i <- j - 1
    } else if (nzchar(l)) out <- c(out, paste0("<p>", inline(l), "</p>"))
    i <- i + 1
  }
  out
}
css <- "body{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;padding:0 16px;color:#222;line-height:1.5}
table{border-collapse:collapse;margin:12px 0}th,td{border:1px solid #ccc;padding:6px 12px;text-align:left}th{background:#f0f0f0}
img{max-width:100%;margin:10px 0}h1{border-bottom:2px solid #ddd;padding-bottom:6px}"
writeLines(c("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Card Fraud Detection Report</title>",
             paste0("<style>", css, "</style></head><body>"), md_to_html(report), "</body></html>"),
           "reports/r_analysis.html", useBytes = TRUE)
cat("Done. Open reports/r_analysis.html in your browser (charts included), or reports/r_analysis.md in VS Code with Ctrl+Shift+V.\n")
cat(sprintf("Precision %.2f, recall %.2f, missed %d\n", precision, recall, missed))