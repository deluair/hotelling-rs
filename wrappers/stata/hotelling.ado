*! version 0.1.0  29dec2026
*! hotelling: Zero-dependency Stata wrapper for the pure-Rust hotelling-rs engine
*!
*! Syntax (empirical estimation -> returns e() estimation results + r() scalars):
*!   hotelling pricevar [if] [in] [, DATE(varname) COMModity(string)
*!       DT(numlist max=1 >0) PATHs(numlist max=1 integer >=1)
*!       BOOTstrap(numlist max=1 integer >=1) PERMutations(numlist max=1 integer >=1)
*!       THReads(numlist max=1 integer >=0) BIN(string) NOHeader]
*!
*! Syntax (theoretical & numerical solvers -> returns r() scalars):
*!   hotelling, SUBcommand(real-options|hotelling|pindyck|pde|lsmc|salant|demo)
*!       [solver options ... BIN(string) NOHeader]
*!
*! Binary resolution order:
*!   1. bin() option
*!   2. HOTELLING_BIN environment variable
*!   3. $CARGO_TARGET_DIR/{release,debug}/{hotelling,hotelling-cli}
*!   4. Repo-relative / CWD target/{release,debug}/{hotelling,hotelling-cli}
*!   5. PATH (`hotelling` / `hotelling-cli`)
*!
*! Zero external SSC packages required (strictly built-in Stata + Mata).

program define hotelling
    version 16.0

    syntax [varlist(numeric max=1 default=none)] [if] [in] [, ///
        SUBcommand(string) ///
        DATE(varname) ///
        COMModity(string) ///
        DT(numlist max=1 >0) ///
        PATHs(numlist max=1 integer >=1) ///
        OOSpaths(numlist max=1 integer >=1) ///
        BOOTstrap(numlist max=1 integer >=1) ///
        PERMutations(numlist max=1 integer >=1) ///
        THReads(numlist max=1 integer >=0) ///
        SEED(numlist max=1 integer >=0) ///
        S0(numlist max=1 >0) ///
        R(numlist max=1 >0) ///
        A(numlist max=1 >0) ///
        B(numlist max=1 >0) ///
        C0(numlist max=1 >=0) ///
        BACKstop(numlist max=1 >0) ///
        PERIods(numlist max=1 integer >=1) ///
        MARKet(string) ///
        R0(numlist max=1 >0) ///
        HORizon(numlist max=1 >0) ///
        STEPs(numlist max=1 integer >=1) ///
        RHO(numlist max=1 >0) ///
        DELTa(numlist max=1 >0) ///
        SIGMa(numlist max=1 >0) ///
        COST(numlist max=1 >=0) ///
        INVest(numlist max=1 >=0) ///
        MAINT(numlist max=1 >=0) ///
        MOTHcost(numlist max=1 >=0) ///
        REACTcost(numlist max=1 >=0) ///
        ABANcost(numlist max=1 >=0) ///
        NX(numlist max=1 integer >=10) ///
        NTAU(numlist max=1 integer >=10) ///
        SCARTel(numlist max=1 >0) ///
        SFRINge(numlist max=1 >0) ///
        CCARTel(numlist max=1 >=0) ///
        CFRINge(numlist max=1 >=0) ///
        MPNE ///
        BIN(string) ///
        NOHeader ///
    ]

    local sub = lower(trim(`"`subcommand'"'))
    if `"`sub'"' == "" {
        if `"`varlist'"' != "" {
            local sub "estimate"
        }
        else {
            display as err "Specify a price variable for empirical estimation, or subcommand(real-options|hotelling|pindyck|pde|lsmc|salant|demo)."
            exit 198
        }
    }

    _hotelling_find_bin, bin(`"`bin'"')
    local binpath `"`r(binpath)'"'

    if `"`sub'"' == "estimate" {
        if `"`varlist'"' == "" {
            display as err "hotelling estimate requires a numeric price variable."
            exit 198
        }
        _hotelling_estimate `varlist' `if' `in', ///
            bin(`"`binpath'"') date(`date') commodity(`"`commodity'"') ///
            dt(`dt') paths(`paths') bootstrap(`bootstrap') ///
            permutations(`permutations') threads(`threads') `noheader'
        _hotelling_mirror_e_to_r
    }
    else if inlist(`"`sub'"', "hotelling", "pindyck", "real-options", "pde", "lsmc", "salant", "demo") {
        _hotelling_solve, subcommand(`"`sub'"') bin(`"`binpath'"') ///
            paths(`paths') oospaths(`oospaths') threads(`threads') seed(`seed') ///
            s0(`s0') r(`r') a(`a') b(`b') c0(`c0') backstop(`backstop') ///
            periods(`periods') market(`"`market'"') r0(`r0') horizon(`horizon') ///
            steps(`steps') rho(`rho') delta(`delta') sigma(`sigma') cost(`cost') ///
            invest(`invest') maint(`maint') mothcost(`mothcost') ///
            reactcost(`reactcost') abancost(`abancost') nx(`nx') ntau(`ntau') ///
            scartel(`scartel') sfringe(`sfringe') ccartel(`ccartel') ///
            cfringe(`cfringe') `mpne' `noheader'
    }
    else {
        display as err `"Unsupported subcommand `sub'; choose estimate, hotelling, pindyck, real-options, pde, lsmc, salant, or demo."'
        exit 198
    }
end

* ---------------------------------------------------------------------------
* Binary Discovery Helper
* ---------------------------------------------------------------------------

program define _hotelling_find_bin, rclass
    version 16.0
    syntax [, BIN(string)]

    local exe ""
    if `"`c(os)'"' == "Windows" {
        local exe ".exe"
    }

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            display as err `"hotelling binary not found: `bin'"'
            exit 601
        }
        return local binpath `"`bin'"'
        exit
    }

    local env_bin : env HOTELLING_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local binpath `"`env_bin'"'
            exit
        }
    }

    local ndirs = 0
    local cargo_td : env CARGO_TARGET_DIR
    if `"`cargo_td'"' != "" {
        local ++ndirs
        local tdir_`ndirs' `"`cargo_td'"'
    }

    capture quietly findfile hotelling.ado
    if _rc == 0 {
        local ado_fn `"`r(fn)'"'
        local ado_norm = subinstr(`"`ado_fn'"', "\", "/", .)
        local repo_root = subinstr(`"`ado_norm'"', "/wrappers/stata/hotelling.ado", "", .)
        if `"`repo_root'"' != `"`ado_norm'"' {
            local ++ndirs
            local tdir_`ndirs' `"`repo_root'/target"'
        }
    }
    local cwd_norm = subinstr(`"`c(pwd)'"', "\", "/", .)
    local ++ndirs
    local tdir_`ndirs' `"`cwd_norm'/target"'

    forvalues i = 1/`ndirs' {
        local tdir `"`tdir_`i''"'
        foreach prof in release debug {
            foreach bname in hotelling hotelling-cli {
                local cand `"`tdir'/`prof'/`bname'`exe'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binpath `"`cand'"'
                    exit
                }
            }
        }
    }

    * Fall back to PATH lookup (`hotelling` then `hotelling-cli`)
    tempfile which_out
    if `"`c(os)'"' == "Windows" {
        quietly shell where hotelling > `"`which_out'"' 2>NUL
    }
    else {
        quietly shell command -v hotelling > `"`which_out'"' 2>/dev/null || command -v hotelling-cli > `"`which_out'"' 2>/dev/null
    }
    capture confirm file `"`which_out'"'
    if _rc == 0 {
        tempname fh
        file open `fh' using `"`which_out'"', read text
        file read `fh' line
        file close `fh'
        local line = trim(`"`line'"')
        if `"`line'"' != "" {
            return local binpath `"`line'"'
            exit
        }
    }

    display as err "Could not locate compiled `hotelling` (`hotelling-cli`) binary. Build with `cargo build --release` or set HOTELLING_BIN / bin()."
    exit 601
end

* ---------------------------------------------------------------------------
* Empirical Estimation Subcommand (`eclass` -> populates e())
* ---------------------------------------------------------------------------

program define _hotelling_estimate, eclass
    version 16.0
    syntax varname(numeric) [if] [in], BIN(string) ///
        [DATE(varname) COMModity(string) DT(string) PATHs(string) ///
         BOOTstrap(string) PERMutations(string) THReads(string) NOHeader]

    marksample touse
    quietly replace `touse' = 0 if `varlist' <= 0 | missing(`varlist')
    quietly count if `touse'
    local nobs = r(N)
    if `nobs' < 24 {
        display as err "hotelling estimate requires at least 24 positive finite observations (found `nobs')."
        exit 2001
    }

    tempfile tmpcsv tmpjson tmperr
    mata: _hotelling_write_csv(`"`tmpcsv'"', `"`varlist'"', `"`date'"', `"`touse'"')

    local args `"estimate --input "`tmpcsv'" --output "`tmpjson'""'
    if `"`commodity'"'    != "" local args `"`args' --commodity "`commodity'""'
    if `"`dt'"'           != "" local args `"`args' --dt `dt'"'
    if `"`paths'"'        != "" local args `"`args' --paths `paths'"'
    if `"`bootstrap'"'    != "" local args `"`args' --bootstrap `bootstrap'"'
    if `"`permutations'"' != "" local args `"`args' --permutations `permutations'"'
    if `"`threads'"'      != "" local args `"`args' --threads `threads'"'

    if `"`c(os)'"' == "Windows" {
        quietly shell "`bin'" `args' >NUL 2>"`tmperr'"
    }
    else {
        quietly shell "`bin'" `args' >/dev/null 2>"`tmperr'"
    }

    local json_ok = 0
    capture confirm file `"`tmpjson'"'
    if _rc == 0 {
        mata: _hotelling_check_json(`"`tmpjson'"')
    }
    if `json_ok' != 1 {
        _hotelling_show_err `"`tmperr'"'
        display as err "hotelling CLI failed to produce valid JSON output."
        exit 198
    }

    * Post core parameter vector e(b) and diagonal variance matrix e(V)
    tempname b V
    mata: _hotelling_load_estimate_to_e(`"`tmpjson'"', `"`b'"', `"`V'"')

    ereturn post `b' `V', obs(`nobs') esample(`touse') depname(`varlist')
    mata: _hotelling_store_flat_json(`"`tmpjson'"', "e")

    ereturn local cmd "hotelling"
    ereturn local subcommand "estimate"
    ereturn local depvar "`varlist'"
    ereturn local binpath `"`bin'"'

    if `"`noheader'"' == "" {
        display as text ""
        display as text "{hline 72}"
        display as text "hotelling-rs (Pure Base Rust) — Empirical Commodity Calibration"
        display as text "{hline 72}"
        display as text "Variable: " as result "`varlist'" ///
            _col(36) as text "Observations: " as result %10.0fc e(N)
        display as text "Threads:  " as result %4.0f e(n_threads_used) ///
            _col(36) as text "Elapsed (ms): " as result %10.2f e(elapsed_ms)
        display as text "{hline 72}"
        display as text %22s "Estimator / Parameter" _col(28) %14s "Estimate" _col(45) %14s "Std. Err." _col(61) %11s "Boot SE"
        display as text "{hline 72}"
        display as text %22s "GBM alpha"        _col(28) as result %14.6f e(gbm_alpha)        _col(45) %14.6f e(gbm_se_alpha)     _col(61) %11.6f e(gbm_bootstrap_se_alpha)
        display as text %22s "GBM sigma"        _col(28) as result %14.6f e(gbm_sigma)        _col(45) %14.6f e(gbm_se_sigma)     _col(61) %11.6f e(gbm_bootstrap_se_sigma)
        if !missing(e(ou_stationary)) & e(ou_stationary) == 1 {
            display as text %22s "1F OU kappa"  _col(28) as result %14.6f e(ou_kappa)         _col(45) %14.6f e(ou_se_kappa)      _col(61) %11.6f e(ou_bootstrap_se_kappa)
            display as text %22s "1F OU theta"  _col(28) as result %14.6f e(ou_theta)         _col(45) %14.6f e(ou_se_theta)
            display as text %22s "1F OU sigma"  _col(28) as result %14.6f e(ou_sigma)         _col(45) %14.6f e(ou_se_sigma)
        }
        display as text %22s "2F SS kappa"      _col(28) as result %14.6f e(ss_kappa)         _col(45) %14.6f e(ss_se_kappa)
        display as text %22s "2F SS mu_xi"      _col(28) as result %14.6f e(ss_mu_xi)         _col(45) %14.6f e(ss_se_mu_xi)
        display as text %22s "2F SS sigma_chi"  _col(28) as result %14.6f e(ss_sigma_chi)     _col(45) %14.6f e(ss_se_sigma_chi)
        display as text %22s "2F SS sigma_xi"   _col(28) as result %14.6f e(ss_sigma_xi)      _col(45) %14.6f e(ss_se_sigma_xi)
        display as text %22s "2F SS rho_chi_xi" _col(28) as result %14.6f e(ss_rho_chi_xi)    _col(45) %14.6f e(ss_se_rho_chi_xi)
        display as text "{hline 72}"
        display as text "Real Options:  DP Entry P* = " as result %12.4f e(ro_dp_entry_trigger) ///
            as text "  (wedge = " as result %6.3f e(ro_dp_option_multiplier) as text "x)"
        display as text "               LSMC IS     = " as result %12.4f e(ro_lsmc_american_call_is) ///
            as text "  OOS = " as result %12.4f e(ro_lsmc_american_call_oos)
        display as text "Diagnostics:   HAC MR t    = " as result %8.3f e(mr_t_stat_hac) ///
            as text " (p=" as result %6.4f e(mr_p_value_hac) as text ")  DW = " as result %6.3f e(diag_durbin_watson)
        display as text "{hline 72}"
    }
end

* Mirror e() scalars into r() so both e(...) and r(...) workflows succeed
program define _hotelling_mirror_e_to_r, rclass
    version 16.0
    local scs : e(scalars)
    foreach s of local scs {
        return scalar `s' = e(`s')
    }
    return local cmd `"`e(cmd)'"'
    return local subcommand `"`e(subcommand)'"'
    return local depvar `"`e(depvar)'"'
end

* ---------------------------------------------------------------------------
* Theoretical / Numerical Solver Subcommands (`rclass` -> populates r())
* ---------------------------------------------------------------------------

program define _hotelling_solve, rclass
    version 16.0
    syntax, SUBcommand(string) BIN(string) ///
        [PATHs(string) OOSpaths(string) THReads(string) SEED(string) ///
         S0(string) R(string) A(string) B(string) C0(string) BACKstop(string) ///
         PERIods(string) MARKet(string) R0(string) HORizon(string) STEPs(string) ///
         RHO(string) DELTa(string) SIGMa(string) COST(string) INVest(string) ///
         MAINT(string) MOTHcost(string) REACTcost(string) ABANcost(string) ///
         NX(string) NTAU(string) SCARTel(string) SFRINge(string) ///
         CCARTel(string) CFRINge(string) MPNE NOHeader]

    local args `"`subcommand' --json"'
    if `"`paths'"'     != "" local args `"`args' --paths `paths'"'
    if `"`oospaths'"'  != "" local args `"`args' --oos-paths `oospaths'"'
    if `"`threads'"'   != "" local args `"`args' --threads `threads'"'
    if `"`seed'"'      != "" local args `"`args' --seed `seed'"'
    if `"`s0'"'        != "" local args `"`args' --s0 `s0'"'
    if `"`r'"'         != "" local args `"`args' --r `r'"'
    if `"`a'"'         != "" local args `"`args' --a `a'"'
    if `"`b'"'         != "" local args `"`args' --b `b'"'
    if `"`c0'"'        != "" local args `"`args' --c0 `c0'"'
    if `"`backstop'"'  != "" local args `"`args' --backstop `backstop'"'
    if `"`periods'"'   != "" local args `"`args' --periods `periods'"'
    if `"`market'"'    != "" local args `"`args' --market "`market'""'
    if `"`r0'"'        != "" local args `"`args' --r0 `r0'"'
    if `"`horizon'"'   != "" local args `"`args' --horizon `horizon'"'
    if `"`steps'"'     != "" local args `"`args' --steps `steps'"'
    if `"`rho'"'       != "" local args `"`args' --rho `rho'"'
    if `"`delta'"'     != "" local args `"`args' --delta `delta'"'
    if `"`sigma'"'     != "" local args `"`args' --sigma `sigma'"'
    if `"`cost'"'      != "" local args `"`args' --cost `cost'"'
    if `"`invest'"'    != "" local args `"`args' --invest `invest'"'
    if `"`maint'"'     != "" local args `"`args' --maint `maint'"'
    if `"`mothcost'"'  != "" local args `"`args' --mothball-cost `mothcost'"'
    if `"`reactcost'"' != "" local args `"`args' --reactivate-cost `reactcost'"'
    if `"`abancost'"'  != "" local args `"`args' --abandon-cost `abancost'"'
    if `"`nx'"'        != "" local args `"`args' --nx `nx'"'
    if `"`ntau'"'      != "" local args `"`args' --ntau `ntau'"'
    if `"`scartel'"'   != "" local args `"`args' --s-cartel `scartel'"'
    if `"`sfringe'"'   != "" local args `"`args' --s-fringe `sfringe'"'
    if `"`ccartel'"'   != "" local args `"`args' --c-cartel `ccartel'"'
    if `"`cfringe'"'   != "" local args `"`args' --c-fringe `cfringe'"'
    if `"`mpne'"'      != "" local args `"`args' --mpne"'

    tempfile tmpjson tmperr
    quietly shell "`bin'" `args' >"`tmpjson'" 2>"`tmperr'"

    local json_ok = 0
    capture confirm file `"`tmpjson'"'
    if _rc == 0 {
        mata: _hotelling_check_json(`"`tmpjson'"')
    }
    if `json_ok' != 1 {
        _hotelling_show_err `"`tmperr'"'
        display as err "hotelling CLI failed to produce valid JSON output."
        exit 198
    }

    mata: _hotelling_store_flat_json(`"`tmpjson'"', "r")
    return local subcommand `"`subcommand'"'
    return local binpath `"`bin'"'

    if `"`noheader'"' == "" {
        display as text ""
        display as text "hotelling-rs Solver [" as result "`subcommand'" as text "] — stored in r():"
        return list
    }
end

program define _hotelling_show_err
    version 16.0
    args errfile
    capture confirm file `"`errfile'"'
    if _rc == 0 {
        tempname fh
        file open `fh' using `"`errfile'"', read text
        file read `fh' line
        while r(eof) == 0 {
            if trim(`"`line'"') != "" {
                display as err `"`line'"'
            }
            file read `fh' line
        }
        file close `fh'
    }
end

* ---------------------------------------------------------------------------
* Pure Mata CSV Writer & RFC-8259 Flat JSON Parser (Zero External Dependencies)
* ---------------------------------------------------------------------------

mata:

void _hotelling_write_csv(
    string scalar path,
    string scalar pricevar,
    string scalar datevar,
    string scalar tousevar
)
{
    real colvector prices, dnum
    string colvector dstr
    real scalar fh, i, n, has_date, is_str_date
    string scalar dfmt

    prices = st_data(., pricevar, tousevar)
    n = rows(prices)
    has_date = (strtrim(datevar) != "")

    fh = fopen(path, "w")
    if (has_date) {
        is_str_date = st_isstrvar(datevar)
        fput(fh, "date,value")
        if (is_str_date) {
            dstr = st_sdata(., datevar, tousevar)
            for (i = 1; i <= n; i++) {
                fput(fh, substr(strtrim(dstr[i]), 1, 10) + "," + strofreal(prices[i], "%21.15g"))
            }
        }
        else {
            dnum = st_data(., datevar, tousevar)
            dfmt = st_varformat(datevar)
            for (i = 1; i <= n; i++) {
                if (dnum[i] >= .) {
                    fput(fh, strofreal(i) + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%td") {
                    fput(fh, strofreal(dnum[i], "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%tc") {
                    fput(fh, strofreal(dofc(dnum[i]), "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%tC") {
                    fput(fh, strofreal(dofC(dnum[i]), "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%tm") {
                    fput(fh, strofreal(dofm(dnum[i]), "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%tq") {
                    fput(fh, strofreal(dofq(dnum[i]), "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else if (substr(dfmt, 1, 3) == "%tw") {
                    fput(fh, strofreal(dofw(dnum[i]), "%tdCCYY-NN-DD") + "," + strofreal(prices[i], "%21.15g"))
                }
                else {
                    fput(fh, strofreal(dnum[i], "%16.0g") + "," + strofreal(prices[i], "%21.15g"))
                }
            }
        }
    }
    else {
        fput(fh, "value")
        for (i = 1; i <= n; i++) {
            fput(fh, strofreal(prices[i], "%21.15g"))
        }
    }
    fclose(fh)
}

string scalar _hotelling_read_all(string scalar path)
{
    real scalar fh
    string scalar line, content
    fh = fopen(path, "r")
    content = ""
    while ((line = fget(fh)) != J(0, 0, "")) {
        content = content + line + char(10)
    }
    fclose(fh)
    return(content)
}

void _hotelling_check_json(string scalar path)
{
    string scalar txt
    txt = strtrim(_hotelling_read_all(path))
    if (strlen(txt) >= 2 & substr(txt, 1, 1) == "{") {
        st_local("json_ok", "1")
    }
    else {
        st_local("json_ok", "0")
    }
}

string scalar _hotelling_short_prefix(string scalar key)
{
    if (key == "schwartz_smith")          return("ss")
    if (key == "mean_reversion_test")     return("mr")
    if (key == "diagnostics")             return("diag")
    if (key == "calibrated_real_options") return("ro")
    return(key)
}

string scalar _hotelling_stata_name(string scalar raw)
{
    string scalar out, ch
    real scalar i, n, code
    out = ""
    n = strlen(raw)
    for (i = 1; i <= n; i++) {
        ch = substr(raw, i, 1)
        code = ascii(ch)
        if ((code >= 48 & code <= 57) | (code >= 65 & code <= 90) |
            (code >= 97 & code <= 122) | ch == "_") {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (strlen(out) > 32) {
        out = substr(out, 1, 32)
    }
    return(out)
}

struct _hotelling_jkv {
    string colvector keys
    real colvector is_num
    real colvector num_vals
    string colvector str_vals
}

struct _hotelling_jkv scalar _hotelling_parse_flat_json(string scalar txt)
{
    struct _hotelling_jkv scalar res
    string colvector keys, str_vals, pstack
    real colvector is_num, num_vals
    real scalar n, pos, depth, start, arr_depth, in_str, ok
    string scalar ch, key, full_key, sval, tok, esc, bslash
    real scalar vnum

    n = strlen(txt)
    pos = 1
    depth = 0
    bslash = char(92)
    pstack = J(32, 1, "")
    keys = J(0, 1, "")
    is_num = J(0, 1, .)
    num_vals = J(0, 1, .)
    str_vals = J(0, 1, "")

    while (pos <= n) {
        ch = substr(txt, pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13) | ch == ",") {
            pos = pos + 1
            continue
        }
        if (ch == "{") {
            depth = depth + 1
            if (depth <= rows(pstack)) pstack[depth] = ""
            pos = pos + 1
            continue
        }
        if (ch == "}") {
            if (depth > 0) depth = depth - 1
            pos = pos + 1
            continue
        }
        if (ch != char(34)) {
            pos = pos + 1
            continue
        }

        /* Parse key string */
        pos = pos + 1
        key = ""
        while (pos <= n) {
            ch = substr(txt, pos, 1)
            pos = pos + 1
            if (ch == char(34)) break
            if (ch == bslash & pos <= n) {
                key = key + substr(txt, pos, 1)
                pos = pos + 1
            }
            else {
                key = key + ch
            }
        }

        /* Skip whitespace and ':' */
        while (pos <= n & (substr(txt, pos, 1) == " " | substr(txt, pos, 1) == char(9) |
               substr(txt, pos, 1) == char(10) | substr(txt, pos, 1) == char(13))) {
            pos = pos + 1
        }
        if (pos > n | substr(txt, pos, 1) != ":") continue
        pos = pos + 1
        while (pos <= n & (substr(txt, pos, 1) == " " | substr(txt, pos, 1) == char(9) |
               substr(txt, pos, 1) == char(10) | substr(txt, pos, 1) == char(13))) {
            pos = pos + 1
        }
        if (pos > n) break

        /* Build flattened key from prefix stack */
        full_key = ""
        for (start = 1; start < depth; start++) {
            if (pstack[start] != "") {
                full_key = (full_key == "" ? pstack[start] : full_key + "_" + pstack[start])
            }
        }
        if (depth >= 1 & pstack[depth] != "") {
            full_key = (full_key == "" ? pstack[depth] : full_key + "_" + pstack[depth])
        }

        ch = substr(txt, pos, 1)
        if (ch == "{") {
            depth = depth + 1
            if (depth <= rows(pstack)) pstack[depth] = _hotelling_short_prefix(key)
            pos = pos + 1
            continue
        }
        if (ch == "[") {
            /* Skip arrays (not scalar), respecting quoted strings */
            arr_depth = 1
            in_str = 0
            pos = pos + 1
            while (pos <= n & arr_depth > 0) {
                ch = substr(txt, pos, 1)
                if (in_str) {
                    if (ch == bslash & pos < n) {
                        pos = pos + 2
                        continue
                    }
                    if (ch == char(34)) in_str = 0
                }
                else {
                    if (ch == char(34)) in_str = 1
                    else if (ch == "[") arr_depth = arr_depth + 1
                    else if (ch == "]") arr_depth = arr_depth - 1
                }
                pos = pos + 1
            }
            continue
        }

        full_key = (full_key == "" ? key : full_key + "_" + key)
        full_key = _hotelling_stata_name(full_key)

        if (ch == char(34)) {
            pos = pos + 1
            sval = ""
            while (pos <= n) {
                ch = substr(txt, pos, 1)
                pos = pos + 1
                if (ch == char(34)) break
                if (ch == bslash & pos <= n) {
                    esc = substr(txt, pos, 1)
                    pos = pos + 1
                    sval = sval + esc
                }
                else {
                    sval = sval + ch
                }
            }
            keys     = keys \ full_key
            is_num   = is_num \ 0
            num_vals = num_vals \ .
            str_vals = str_vals \ sval
        }
        else if (substr(txt, pos, 4) == "true") {
            pos = pos + 4
            keys     = keys \ full_key
            is_num   = is_num \ 1
            num_vals = num_vals \ 1
            str_vals = str_vals \ ""
        }
        else if (substr(txt, pos, 5) == "false") {
            pos = pos + 5
            keys     = keys \ full_key
            is_num   = is_num \ 1
            num_vals = num_vals \ 0
            str_vals = str_vals \ ""
        }
        else if (substr(txt, pos, 4) == "null") {
            pos = pos + 4
            keys     = keys \ full_key
            is_num   = is_num \ 1
            num_vals = num_vals \ .
            str_vals = str_vals \ ""
        }
        else {
            start = pos
            while (pos <= n) {
                ch = substr(txt, pos, 1)
                if (ch == "," | ch == "}" | ch == "]" | ch == " " |
                    ch == char(9) | ch == char(10) | ch == char(13)) break
                pos = pos + 1
            }
            tok = substr(txt, start, pos - start)
            vnum = strtoreal(tok)
            ok = (vnum < .)
            keys     = keys \ full_key
            is_num   = is_num \ 1
            num_vals = num_vals \ (ok ? vnum : .)
            str_vals = str_vals \ ""
        }
    }

    res.keys     = keys
    res.is_num   = is_num
    res.num_vals = num_vals
    res.str_vals = str_vals
    return(res)
}

real scalar _hotelling_lookup(struct _hotelling_jkv scalar kv, string scalar key)
{
    real scalar i
    for (i = 1; i <= rows(kv.keys); i++) {
        if (kv.keys[i] == key & kv.is_num[i] == 1) {
            return(kv.num_vals[i])
        }
    }
    return(.)
}

void _hotelling_load_estimate_to_e(
    string scalar json_path,
    string scalar bname,
    string scalar vname
)
{
    string scalar txt
    struct _hotelling_jkv scalar kv
    real rowvector b
    real matrix V
    string matrix cnames
    real scalar se, v

    txt = _hotelling_read_all(json_path)
    kv = _hotelling_parse_flat_json(txt)

    b = J(1, 7, 0)
    v = _hotelling_lookup(kv, "gbm_alpha");     b[1] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "gbm_sigma");     b[2] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "ss_kappa");      b[3] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "ss_mu_xi");      b[4] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "ss_sigma_chi");  b[5] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "ss_sigma_xi");   b[6] = (v < . ? v : 0)
    v = _hotelling_lookup(kv, "ss_rho_chi_xi"); b[7] = (v < . ? v : 0)

    V = J(7, 7, 0)
    se = _hotelling_lookup(kv, "gbm_se_alpha");    V[1, 1] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "gbm_se_sigma");    V[2, 2] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "ss_se_kappa");     V[3, 3] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "ss_se_mu_xi");     V[4, 4] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "ss_se_sigma_chi"); V[5, 5] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "ss_se_sigma_xi");  V[6, 6] = (se < . & se >= 0 ? se * se : 0)
    se = _hotelling_lookup(kv, "ss_se_rho_chi_xi"); V[7, 7] = (se < . & se >= 0 ? se * se : 0)

    cnames = (
        "GBM", "alpha" \
        "GBM", "sigma" \
        "SS2F", "kappa" \
        "SS2F", "mu_xi" \
        "SS2F", "sigma_chi" \
        "SS2F", "sigma_xi" \
        "SS2F", "rho_chi_xi"
    )

    st_matrix(bname, b)
    st_matrixcolstripe(bname, cnames)
    st_matrix(vname, V)
    st_matrixrowstripe(vname, cnames)
    st_matrixcolstripe(vname, cnames)
}

void _hotelling_store_flat_json(string scalar json_path, string scalar target)
{
    string scalar txt, prefix, k
    struct _hotelling_jkv scalar kv
    real scalar i

    txt = _hotelling_read_all(json_path)
    if (strlen(strtrim(txt)) == 0) {
        errprintf("hotelling CLI produced empty JSON output.\n")
        exit(198)
    }
    kv = _hotelling_parse_flat_json(txt)
    prefix = (target == "e" ? "e(" : "r(")

    for (i = 1; i <= rows(kv.keys); i++) {
        k = kv.keys[i]
        if (k == "" | k == "N") continue
        if (kv.is_num[i] == 1) {
            if (kv.num_vals[i] < .) {
                st_numscalar(prefix + k + ")", kv.num_vals[i])
            }
        }
        else {
            st_global(prefix + k + ")", kv.str_vals[i])
        }
    }
}

end
