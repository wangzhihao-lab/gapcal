## E33: export the per-fold internals of Sen & Saha (2026), PM2.5 application, random folds,
## for the code-to-code comparison in code/e33_sw_compare.py.
##
## Nothing here re-implements their methods. The data set-up and run_one() come from their
## Real_data_analysis.R: the file is parsed and only the top-level statements before the
## first run section ("folds <- run_all(...)") are evaluated. Their method functions
## (run_method, method_w_fc, method_scp, method_naive) get trace() exit hooks that only
## copy local variables into an environment; the hooks draw no random numbers, so every
## exported number comes from their unchanged code path and random stream. Folds are run
## one after another (no mclapply), which does not change the results: run_one() sets the
## seed at the start of every (method, fold) task.
##
## Input: a working copy of their repository laid out as in the repository (the script
## setwd()s there because their code uses paths relative to the repository root):
##   <work>/Simulation_codes/Utils.R, <work>/Real_data_codes/Real_data_analysis.R,
##   <work>/Real_data_codes/EPA_data/monitors.csv
## Output (<out>, created): for each method m in {naive, gscp_rf_oob, lscp_rf_oob, w_fc}
##   points_<m>.csv  one row per fitting, calibration and test monitor of every fold, in
##                   the order the method used them (role fit/cal/test, pos 1..), with
##                   coordinates, response, forest prediction, residual and the
##                   method's own quantities (scores, kriging means and variances,
##                   interval bounds);
##   theta_<m>.csv   one row per fold: covariance parameters, threshold, set sizes;
##   run_one_<m>.csv what their run_one() returned (to compare with random_folds.csv);
## plus matern_check.csv (geoR::matern on a distance grid at each fold's GSCP parameters)
## and session.txt (R and package versions). Numbers are written with 17 significant
## digits (exact round trip).
##
## Run (project root, conda env gapcal-sw-r, no network needed):
##   Rscript --vanilla code/e33_export.R runs/e33_sw_repro/work runs/e33_sw_repro/export [first:last]

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript --vanilla code/e33_export.R <work> <out> [first:last]")
work <- normalizePath(args[1], mustWork = TRUE)
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
out <- normalizePath(args[2], mustWork = TRUE)
fold_sel <- if (length(args) >= 3) eval(parse(text = args[3])) else NULL
setwd(work)

## ---- their set-up: statements of Real_data_analysis.R before the first run section ----
ex <- parse("Real_data_codes/Real_data_analysis.R", keep.source = FALSE)
is_run <- vapply(ex, function(e) is.call(e) && identical(e[[1]], as.name("<-")) &&
                   identical(e[[2]], as.name("folds")), logical(1))
stopifnot(any(is_run))
first_run <- which(is_run)[1]
for (i in seq_len(first_run - 1)) eval(ex[[i]], envir = globalenv())
stopifnot(exists("run_one"), exists("run_method"), exists("METHODS"), K == 20)
if (is.null(fold_sel)) fold_sel <- seq_len(K)

## ---- capture hooks (copy locals on exit; no computation, no random numbers) ----
.cap <- new.env()
invisible(suppressMessages({
  trace("run_method", print = FALSE, exit = quote(assign("rm", list(
    method = method, fit = fit, cal = cal, test = test, res = res, iv = iv, out = out),
    envir = .cap)))
  trace("method_w_fc", print = FALSE, exit = quote(assign("w", list(
    fit = fit, cal = cal, test = test, oob = mfit$oob, r_oob = r_oob, th = th,
    r_cal = r_cal, pc = pc, e = e, kt = kt), envir = .cap)))
  trace("method_scp", print = FALSE, exit = quote(assign("s", list(
    fit = fit, cal = cal, test = test, mu_fit = mu_fit, mu_cal = mu_cal,
    mu_test = mu_test, r_fit = r_fit, r_cal = r_cal, th = th, c00 = c00, kc = kc,
    kt = kt, delta = delta, eta_al = eta_al, iv = iv,
    n_oob_na = sum(is.na(m$predictions))), envir = .cap)))
}))
## METHODS holds the closures it was built with; point the two direct entries at the
## traced versions (gscp/lscp call method_scp by name and see the traced one already).
METHODS$w_fc <- method_w_fc
METHODS$naive <- method_naive

num17 <- function(x) ifelse(is.na(x), "NA", ifelse(is.infinite(x),
                            ifelse(x > 0, "Inf", "-Inf"), sprintf("%.17g", x)))
wcsv <- function(df, path) {
  for (nm in names(df)) if (is.double(df[[nm]])) df[[nm]] <- num17(df[[nm]])
  write.csv(df, path, row.names = FALSE, quote = TRUE, na = "NA")
}
base_rows <- function(k, role, idx) data.frame(
  fold = k, role = role, pos = seq_along(idx), row = idx, station = dat$station_id[idx],
  s1 = S[idx, 1], s2 = S[idx, 2], y = y[idx], stringsAsFactors = FALSE)
pad <- function(df, cols) { for (c in cols) if (!c %in% names(df)) df[[c]] <- NA_real_; df }

pts <- list(); ths <- list(); ro <- list(); mat <- list()
U_GRID <- c(0, 1e-4, 1e-3, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1, 1.5)

for (k in fold_sel) {
  for (meth in methods) {
    rm(list = ls(.cap), envir = .cap)
    t0 <- proc.time()[["elapsed"]]
    r1 <- run_one(meth, "random", k)          # their function, unchanged
    el <- proc.time()[["elapsed"]] - t0
    cr <- .cap$rm
    ro[[meth]][[length(ro[[meth]]) + 1]] <- data.frame(fold = k, r1[setdiff(names(r1), "region")])
    iv <- cr$iv
    tst <- base_rows(k, "test", cr$test)
    tst$lower <- iv$lower[match(seq_along(cr$test), iv$point)]
    tst$upper <- iv$upper[match(seq_along(cr$test), iv$point)]
    if (meth == "w_fc") {
      w <- .cap$w
      stopifnot(identical(w$cal, cr$cal[w$pc]), identical(w$test, cr$test))
      f <- base_rows(k, "fit", w$fit); f$pred <- w$oob; f$resid <- w$r_oob
      cc <- base_rows(k, "cal", w$cal); cc$pred <- y[w$cal] - w$r_cal; cc$resid <- w$r_cal
      cc$score <- w$e
      tst$centre <- cr$res$centre; tst$scale <- cr$res$scale
      tst$krig_m <- w$kt$m; tst$krig_v <- w$kt$v
      tst$pred <- tst$centre - tst$krig_m
      th <- data.frame(fold = k, sigma2 = w$th$sigma2, phi = w$th$phi, tau2 = w$th$tau2,
                       c00 = w$th$c00, q = iv$q[1])
    } else if (meth %in% c("gscp_rf_oob", "lscp_rf_oob")) {
      s <- .cap$s
      stopifnot(identical(s$cal, cr$cal), identical(s$test, cr$test))
      f <- base_rows(k, "fit", s$fit); f$pred <- s$mu_fit; f$resid <- s$r_fit
      cc <- base_rows(k, "cal", s$cal); cc$pred <- s$mu_cal; cc$resid <- s$r_cal
      cc$kc_m <- s$kc$m; cc$kc_nu <- s$kc$nu; cc$score <- s$delta
      tst$pred <- s$mu_test; tst$krig_m <- s$kt$m; tst$krig_v <- s$kt$nu
      tst$centre <- s$mu_test + s$kt$m; tst$scale <- sqrt(s$kt$nu)
      th <- data.frame(fold = k, nugget = unname(s$th[1]), psill = unname(s$th[2]),
                       range = unname(s$th[3]), smooth = unname(s$th[4]), c00 = s$c00,
                       eta10 = unname(s$eta_al[ALPHA_RUN == 0.10]), n_oob_na = s$n_oob_na)
      if (meth == "gscp_rf_oob")
        mat[[length(mat) + 1]] <- data.frame(fold = k, u = U_GRID,
          matern = geoR::matern(U_GRID, unname(s$th[3]), unname(s$th[4])))
    } else {
      f <- base_rows(k, "fit", cr$fit)
      cc <- base_rows(k, "cal", cr$cal); cc$score <- cr$res$scores
      cc$pred <- y[cr$cal] - cr$res$scores; cc$resid <- cr$res$scores
      tst$centre <- cr$res$centre; tst$scale <- cr$res$scale; tst$pred <- tst$centre
      th <- data.frame(fold = k, q = iv$q[1])
    }
    th$n_fit <- length(cr$fit); th$n_cal <- length(cr$cal); th$n_test <- length(cr$test)
    th$seconds <- el
    tst$covered <- r1$covered[match(seq_along(cr$test), r1$point)]
    tst$width <- r1$width[match(seq_along(cr$test), r1$point)]
    cols <- c("pred", "resid", "score", "kc_m", "kc_nu", "krig_m", "krig_v", "centre",
              "scale", "lower", "upper", "covered", "width")
    pts[[meth]][[length(pts[[meth]]) + 1]] <- rbind(pad(f, cols)[c(names(f)[1:8], cols)],
      pad(cc, cols)[c(names(cc)[1:8], cols)], pad(tst, cols)[c(names(tst)[1:8], cols)])
    ths[[meth]][[length(ths[[meth]]) + 1]] <- th
    cat(sprintf("fold %2d %-12s %5.1f s  n_test %d\n", k, meth, el, length(cr$test)))
  }
}

for (meth in methods) {
  wcsv(do.call(rbind, pts[[meth]]), file.path(out, sprintf("points_%s.csv", meth)))
  wcsv(do.call(rbind, ths[[meth]]), file.path(out, sprintf("theta_%s.csv", meth)))
  wcsv(do.call(rbind, ro[[meth]]), file.path(out, sprintf("run_one_%s.csv", meth)))
}
wcsv(do.call(rbind, mat), file.path(out, "matern_check.csv"))
pk <- c("ranger", "BRISC", "RANN", "readr", "scp", "geoR")
writeLines(c(R.version.string, sprintf("%s %s", pk, vapply(pk, function(p)
  as.character(packageVersion(p)), "")), sprintf("BLAS: %s", extSoftVersion()[["BLAS"]]),
  sprintf("La_library: %s", La_library()), sprintf("RNGkind: %s",
  paste(RNGkind(), collapse = " ")), sprintf("folds: %s", paste(fold_sel, collapse = ","))),
  file.path(out, "session.txt"))
cat("done\n")
