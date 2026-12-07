import sys
import os
import re
import glob
import xmltodict
import numpy as np
import json

from collections import OrderedDict

from darwin.ModelEngineAdapter import ModelEngineAdapter, register_engine_adapter
from darwin.ModelRun import ModelRun

import darwin.utils as utils

from darwin.Log import log
from darwin.options import options

from darwin.Template import Template
from darwin.ModelCode import ModelCode
from darwin.omega_search import apply_omega_bands, get_bands, get_max_search_block

from .utils import match_vars, remove_comments, get_omega_block


class NLMXREngineAdapter(ModelEngineAdapter):

    @staticmethod
    def get_engine_name() -> str:
        return 'nlmxr'

    @staticmethod
    def init_template(template: Template):
        template_text = template.template_text

        template.theta_block = get_variable_block(template_text, "$THETA")
        template.omega_block = get_variable_block(template_text, "$OMEGA")
        template.sigma_block = get_variable_block(template_text, "$SIGMA")

        _check_for_prior(template_text)
        _check_for_multiple_probs(template_text)

    @staticmethod
    def get_max_search_block(template: Template) -> tuple:
        return get_max_search_block(template.template_text, template.tokens,
                                    r'(^\s*\$OMEGA\b[^$]*;\s*search\s+band.*?\n([^$]+))', get_omega_block)

    @staticmethod
    def init_engine():

        return True

    @staticmethod
    def get_error_messages(run: ModelRun, run_dir: str)-> tuple[bool, list]:
        """
        not needed for NLMXR
        """
        warning = ""
        err = ""
        return warning, err

    @staticmethod
    def get_nlxr_error_messages_list(these_messages):
        """Message templates and convergence classifications extracted from NLMXErrorMessages.html."""
        all_messages = [
            {'Message (template)': 'last objective function was not at minimum, possible problems in optimization', 'Converged?': '❌ Not converged'},
            {'Message (template)': "final objective (<x>) is above the initial estimates' (<y>)", 'Converged?': '❌ Not converged'},
            {'Message (template)': 'final objective is <d> above the best evaluated; not converged',  'Converged?': '❌ Not converged'},
            {'Message (template)': "final estimates replaced by the lowest evaluated point / final ETAs of <n> subjects re-solved from the best iterate's", 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'Hessian reset during optimization; (can control by foceiControl(resetHessianAndEta=.))', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'initial ETAs were nudged; (can control by foceiControl(etaNudge=., etaNudge2=))', 'Converged?': '✅ Converged'},
            {'Message (template)': 'ETAs were reset to zero during optimization; (Can control by foceiControl(resetEtaP=.))', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'mu-referenced Thetas were reset during optimization; (Can control by foceiControl(resetThetaP=.,...))', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'thetas were reset during optimization because of a zero gradient', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'Theta reset (zero/bad gradient values); Switch to bobyqa', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'Theta reset (ETA drift) / Posthoc reset', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': "reset of '<theta>' skipped: back at its bound / theta reset moved one or more parameters back within their bounds", 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': "'<theta>' has a flat gradient; fixed at its initial value", 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'zero gradient replaced with small number (<x>)', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'gradient problems with initial estimate; see $scaleInfo (also ... and covariance / ... with covariance )', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'tolerances were reduced during Gill Gradient, so it was repeated <n>/<m> times', 'Converged?': '✅ Converged'},
            {'Message (template)': 'tolerances (atol/rtol) were increased (after <n> bad solves) for some difficult ODE solving during the optimization (also the temporarily increased form)','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'analytic gradient: tolerances increased for some subjects (also the temporary form)', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'analytic outer gradient declined; used finite differences / analytic gradient off: external likelihood contribution / analytic gradient: pooled solve disabled (...)', 'Converged?': '✅ Converged'},
            {'Message (template)': 'outer bobyqa search stalled; retrying with a wider rhobeg', 'Converged?': '✅ Converged'},
            {'Message (template)': 'Outer Hessian unavailable; restarting gradient-only nlminb / analytic outer Hessian ... trust uses BFGS', 'Converged?': '✅ Converged'},
            {'Message (template)': 'outer trust stopped short of a stationary point', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'mu-referenced regression clamped <...> to the parameter boundaries; see foceiControl(muModelClampRetries=)',  'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'bad solve during optimization','Converged?': '⚠️ Converged, check (❌ if it persists or the final OFV is\naffected)'},
            {'Message (template)': 'stopped at the time limit / stopped early by user request', 'Converged?': '❌ Not converged'},
            {'Message (template)': '<n> subjects have non-stationary EBEs; see $ebeStationarity', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': '<n> EBEs re-solved from their probe; OFV changed by <d>','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'non-positive definite individual Hessian at solution(ID=<id>); FOCEi objective functions may not be comparable',  'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'no population parameters to estimate; changing to a EBE estimation', 'Converged?': '✅ Converged'},
            {'Message (template)': 'Passed the initial etas from the last fit', 'Converged?': '✅ Converged'},
            {'Message (template)': 'omega block zero cov is estimated: ... / omega same() sharing dropped to build the inverse / omega refused; used a floored diagonal instead','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'omega nearly singular; corrected within cholAccept / omega not positive definite; tables use its nearest PD matrix / singular omega; used a floored diagonal for tables / non-finite omega values zeroed for tables', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'omega collapse probe lowered objective by <d>: <etas> / omega collapse probe kept the original fit: <etas>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': '<reason>: linCmt() carry gradient off for this fit / linCmt() ... carry detection failed; standard gradient used / <eta> has an approximate gradient (<n> carry columns)', 'Converged?': '✅ Converged'},
            {'Message (template)': 'dosing-parameter (f/alag) event sensitivities not loaded','Converged?': '✅ Converged'},
            {'Message (template)': 'error calculating tables, returning without table step (a related console-only warning, tables step failed, fit has no tables (see $runInfo) , is\nraised after $runInfo is assembled)', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'gammaMethod="individual"... / gammaMethod="global"... (long explanation)', 'Converged?': '✅ Converged'},
            {'Message (template)': 'E-step only (nIter=0): fixed parameters, <...>', 'Converged?': '✅ Converged (no estimation)'},
            {'Message (template)': 'omega variance floored at 1e-6: <etas>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'npBurke: interior-point solver hit the iteration cap (<n>) without converging (...)', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'residual param endpoint unknown; moment warm start skipped and other warm start notes', 'Converged?': '✅ Converged'},
            {'Message (template)': 'large AGQ grid: <n>^<d> = <N> nodes; consider a lower nAGQ / large quadrature grid: ...', 'Converged?': '✅ Converged'},
            {'Message (template)': 'R matrix non-positive definite but corrected by R = sqrtm(R%*%R)',  'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': 'R matrix non-positive definite but corrected (because of cholAccept)', 'Converged?': '🟡 SEs unreliable (mild)'},
            {'Message (template)': 'S matrix non-positive definite but corrected by S = sqrtm(S%*%S) / S matrix non-positive definite but corrected (because of cholAccept)', 'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': '<R or S> matrix seems singular; Using pseudo-inverse', 'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': 'sandwich matrix corrected; compare it to $covR or $covS', 'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': '“<request>” not usable (<why>); <installed “x”\n| no covariance> where <why> is\ne.g. R not PD: <names> uninformed/negative/unidentified/collinear , S not PD: <n> subjects < <p> parameters , R failed , sandwich doubtful , all variances < 1e-7', 'Converged?': '🟡 SEs unreliable (or none)'},
            {'Message (template)': 'covariance step failed / covariance step failed: <why> / covariance failed: objective not evaluable at its tolerances / FOCEi covariance not computed/installed (<why>)', 'Converged?': '🟡 No SEs'},
            {'Message (template)': '"t1", "t2" near boundary; covariance not calculated', 'Converged?': '🟡 No SEs'},
            {'Message (template)': '“<m>” is not positive definite; installed as\n“<|m|>” (sqrtm) / "<label>" installed instead of the requested "<what>" / "<m>" <reason>; kept "<x>"', 'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': 'covariance step: inner sensitivities approximated by numeric differences / numerical difficulties solving forward sensitivity inner problem... / covariance step: atol/rtol increased ...',  'Converged?': '🟡 SEs approximate'},
            {'Message (template)': '"<covMethod>" is conditional on the ETAs; setCov() gives the marginal', 'Converged?': '🟡 SEs approximate'},
            {'Message (template)': 'covariance not in proper form, can access value in $covDebug', 'Converged?': '🟡 No SEs'},
            {'Message (template)': '<n> residual degrees of freedom; covariance step failed / "nls" <reason>; covariance step failed / R matrix <reason>; corrected as "r+" or “|r|”', 'Converged?': '🟡 SEs unreliable / none'},
            {'Message (template)': 'no population parameters in the model, no covariance matrix calculated / "linFim" failed; ... / no "<label>" SE for non-mu-referenced theta(s) ...', 'Converged?': '🟡 SEs partial / none'},
            {'Message (template)': 'mixture proportion near 0/1; its SE is shrunk by the p(1-p) scale / mixture proportion SE skipped; not at the score-zero point', 'Converged?': '🟡 SEs unreliable'},
            {'Message (template)': 'parameters plateaued; stopped at iteration <i> of <n>', 'Converged?': '✅ Converged'},
            {'Message (template)': 'auto burn-in used <n> iterations', 'Converged?': '✅ Converged'},
            {'Message (template)': 'burn-in hit nBurnMax, still trending: <pars>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'estimates diverged: <pars>', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'omega has non-finite values; model may be over-parameterized / all omega variances are zero; ... / omega variance collapsed to zero: <etas>', 'Converged?': '⚠️ Converged, check (❌ if non-finite)'},
            {'Message (template)': 'MCMC acceptance low (...); try a smaller rmcmc / MCMC acceptance high (...); try a larger rmcmc',  'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'closed form: ...; numerical (newuoa): ...; stochastic: ...', 'Converged?': '✅ Converged'},
            {'Message (template)': 'variance residual estimates transformed from standard deviation', 'Converged?': '✅ Converged'},
            {'Message (template)': 'one or more estimated mixture probabilities collapsed toward 0/1 or required rescaling; ...',  'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'conditional mode failed for <n> subjects; kept SAEM eta', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': '<what> not PD; used its nearest PD matrix / <what> repair changed its variances', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'etas not matched to the SAEM Omega columns; Omega rows left out', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'fit degraded, no tables: <error>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': '-2LL grid too large; used nnodesGq=<n>', 'Converged?': '✅ Converged'},
            {'Message (template)': "modeled residual error for '<cond>'; fit as dnorm() likelihood / residual error depends on an eta; MCMC nu raised to <nu> / temporary eta for eta-less likelihood theta(s): ...", 'Converged?': '✅ Converged'},
            {'Message (template)': 'random draws exceed the seed range; some seeds repeat', 'Converged?': '✅ Converged'},
            {'Message (template)': 'maximum number of iterations (maxIter = <n>) reached without convergence', 'Converged?': '❌ Not converged'},
            {'Message (template)': '... PNLS step ... (for example step halving factor\nreduced below minimum in PNLS step )', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'Iteration <i>, LME step: nlminb() did not converge (code = <c>).', 'Converged?': '⚠️ / ❌ Not converged'},
            {'Message (template)': "final objective (<x>) is above the initial estimates' (<y>)", 'Converged?': '❌ Not converged'},
            {'Message (template)': 'exited without a verified stationary point; try larger rmax/iterlim', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'NaN symbolic gradients were resolved with finite differences', 'Converged?': '✅ Converged'},
            {'Message (template)': 'solved items that were NaN/NA were replaced with 0.0', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'tolerances (atol/rtol) were increased ...', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'matExp() with indLin() forcing: sensitivities use the ODE form', 'Converged?': '✅ Converged'},
            {'Message (template)': 'Optimizer-native warnings (for example from nlminb , lbfgsb3c or minqa )','Converged?': 'Depends; read the text'},
            {'Message (template)': 'ELBO converged at iteration <i> of <n> (emviControl(tol=))', 'Converged?': '✅ Converged'},
            {'Message (template)': 'step-size search hit the top of etaCandidates; consider widening (also bottom )', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'covariate search used L0Learn, not the exact search / encoder: small parallel deviation; ... / pinCovariates=FALSE: ... / covariate selection pinned to model-specified covariates / fixCov=TRUE ...', 'Converged?': '✅ Converged'},
            {'Message (template)': 'correlated etas found; declare an omega block to refine jointly', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'mStepObjective="elbo": used nonMuTheta="regress" / analytic gradient out of scope; used nonMuTheta="regress"', 'Converged?': '✅ Converged'},
            {'Message (template)': 'mixture class <k> has no subjects (max posterior < <p>); try new starts', 'Converged?': '❌ Not converged (not identifiable)'},
            {'Message (template)': 'mixture classes <i> and <j> are indistinguishable at the estimates', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': '<n> subject(s) had zero/underflowed mixture likelihood in all components; falling back to prior probabilities ...', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'high eta shrinkage (>=30%): eta.ka, eta.cl, +N more', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'estimate at its bound: "t1", ...', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'omega collapsed (<<limit> x initial): <etas> / omega at lower bound (initial/<v>): <etas>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'highly correlated estimates: a/b (0.97), ...', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'covariance condition number is large (<c> > <limit>)', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'SEs at a non-stationary estimate (decrement <d>); polish with focei', 'Converged?': '⚠️ Converged, check (🟡 SEs)'},
            {'Message (template)': 'IWRES positively/negatively autocorrelated within subjects: Durbin-Watson <x>', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'OFV moves <x> at 10x tighter ODE tolerance / OFV not finite at 10x tighter ODE tolerance', 'Converged?': '⚠️ Converged, check (❌ if not finite)'},
            {'Message (template)': 'could not evaluate the likelihood penalty at the estimates / population likelihood penalty added to objective after fit / likelihood penalty excluded from objective (see $likPenalty)', 'Converged?': '⚠️ / ✅'},
            {'Message (template)': 'BIC could not link thetas to etas; they use log(nobs)','Converged?': '✅ Converged'},
            {'Message (template)': 'IWRES shrinkage is strongly negative; check the residual model', 'Converged?': '⚠️ Converged, check'},
            {'Message (template)': "some ID(s) could not solve the ODEs correctly; These values are replaced with 'NA'", 'Converged?': '❌ Not converged (if during estimation) / ⚠️ (if only in\ntables)'},
            {'Message (template)': 'some ID(s) did not converge the inductive linearization; ...', 'Converged?': '❌ Not converged'},
            {'Message (template)': "steady state did not converge within 'maxSS' doses ...",'Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'exited from at least one while after <n> iterations, ...','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'npde decorrelation used <Cholesky pseudo-inverse |\nEigen-values | …> for <p>%, id: <ids> / npde decorrelation failed (return normalized prediction discrepancies)','Converged?': '✅ Converged'},
            {'Message (template)': "some duplicate columns were dropped / change model defined '<a>' to '<b>' in table (conflicts with reserved names) / censoring method requires npde, adding npde / 'keep' contains <...> which are output when needed, ignoring these items", 'Converged?': '✅ Converged'},
            {'Message (template)': 'mixture not passed to table; mixest/mixnum read 0', 'Converged?': '✅ Converged'},
            {'Message (template)': "the confidence interval of '<n>' was dropped: its back-transform could not be reproduced / unknown function '<f>' for manual backtransform, ...",'Converged?': '✅ Converged'},
            {'Message (template)': 'NONMEM terminated due to rounding errors, but reading into nlmixr2/rxode2 anyway','Converged?': '❌ Not converged (estimates are often usable as a start)'},
            {'Message (template)': 'NONMEM unsuccessful, but reading into nlmixr2/rxode2 anyway', 'Converged?': '❌ Not converged'},
            {'Message (template)': 'NONMEM exited with status <s> after estimation; its output (like the tables) may be incomplete','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'since NONMEM did not output between subject variability, assuming all ETA(#) are zero','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'without predictions output, absolute/relative difference between nlmixr2 and NONMEM predictions cannot be calculated','Converged?': '⚠️ Converged, check'},
            {'Message (template)': 'there are NaNs in the covariance in monolix, not included in nlmixr2 fit; check model results', 'Converged?': '🟡 No SEs (MLX: Fisher information matrix not invertible)'},
            {'Message (template)': 'any lixoftConnectors warning', 'Converged?': 'Depends; read the text'},
            {'Message (template)': 'IPRED relative difference compared to Monolix IPRED: ... (and the PRED and absolute forms)', 'Converged?': '✅ Converged '},
            {'Message (template)': "monolix model: '<file>'", 'Converged?': '✅ Converged'}
        ]
        # find these messages in all_messages
        converged = True
        short_messages = []
        for this_message in these_messages:
            converged_status = next(
                (item['Converged?'] for item in all_messages if item.get('Message (template)') == this_message), None
                if not converged_status  == '✅ Converged':
                    converged = False

        return converged, short_messages

    @staticmethod
    def get_error_messages_nlmxr(these_messages):
        """
        Reads messages from th JSON file written by R.
        """
        errors = NLMXREngineAdapter.get_nlxr_error_messages_list(these_messages)


        lst = _read_file(run.output_file_name, run.run_dir)
        if re.search(r'\*\*\*\* NONMEM LICENSE HAS EXPIRED \*\*\*\*', lst, flags=re.RegexFlag.MULTILINE):
            return '', '**** NONMEM LICENSE HAS EXPIRED ****'

       # errors = ['PK PARAMETER FOR',
       #           'IS TOO CLOSE TO AN EIGENVALUE',
       #           'F OR DERIVATIVE RETURNED BY PRED IS INFINITE (INF) OR NOT A NUMBER (NAN)',
       #           'OCCURS DURING SEARCH FOR ETA AT INITIAL VALUE, ETA=0',
       #           'A ROOT OF THE CHARACTERISTIC EQUATION IS ZERO BECAUSE']

       # lines = _file_to_lines(os.path.join(run.run_dir, "PRDERR"))
        lines = ""
        if lines:
            found = False
            for error in errors:
                for line in lines:
                    if error in line and not (line.strip() + " ") in prd_err:
                        prd_err += line.strip() + " "
                        found = True

            if not found:  # only write this once, if nothing is found
                prd_err += f"Unidentified error in PRDERR for model run {run.generation}, {run.model_num}\n"

        mu_warning = ' (MU_WARNING 26) DATA ITEM(S) USED IN DEFINITION OF MU_(S) SHOULD BE CONSTANT FOR INDIV. REC.:\n'

        warnings = [' (WARNING  31) $OMEGA INCLUDES A NON-FIXED INITIAL ESTIMATE CORRESPONDING TO\n',
                    ' (WARNING  41) NON-FIXED PARAMETER ESTIMATES CORRESPONDING TO UNUSED\n',
                    ' (WARNING  40) $THETA INCLUDES A NON-FIXED INITIAL ESTIMATE CORRESPONDING TO\n',
                    mu_warning]

        # really not sure what to do with the mu referencing warning, warning is generated regardless
        # of whether there are time varying covariates
        short_warnings = ['NON-FIXED OMEGA',
                          'NON-FIXED PARAMETER',
                          'NON-FIXED THETA',
                          'Covariates should not be time varying with MU ref']

        f_msg = _file_to_lines(os.path.join(run.run_dir, "FMSG"))

        for warning, short_warning in zip(warnings, short_warnings):
            if warning not in f_msg:
                continue

            if warning == mu_warning:
                where = f_msg.index(mu_warning)
                covar_name = f_msg[where + 1].strip()
                warning_message = f"With MU ref {covar_name} should be constant for individuals"
            else:
                warning_message = short_warning

            nm_translation_message += ', ' + warning_message

        errors = [' AN ERROR WAS FOUND IN THE CONTROL STATEMENTS.\n']

        # if an error is found, print out the rest of the text immediately, and add to errors
        for error in errors:
            if error in f_msg:
                start = f_msg.index(error)

                error_text = ''.join(f_msg[start:])

                nm_translation_message += error_text

                break

        nm_translation_message = re.sub(r'^,\s*', '', nm_translation_message, flags=re.RegexFlag.MULTILINE)

        # try to sort relevant message?
        # key are
        # (WARNING  31) - non-fixed OMEGA
        # (WARNING  41) - non-fixed parameter
        # (WARNING  40) - non-fixed theta

        return prd_err, nm_translation_message

    def _make_control_impl(self, control: str, template: Template, model_code: ModelCode, phenotype: OrderedDict):
        """
        add running model and  writing json file to end
        """
        bands = ""
        control = control + """
data <- read.csv(dataFile) # data file to be defined by user in template or tokens.json
                                    # as dataFile = path_to_data (literal)
fit <- nlmixr2(model, data, est = estOptions) # model MUST be alled model
library(jsonlite)
library(stringr)
ntheta <- nrow(fit$parFixed[!endsWith(row.names(fit$parFixed),".err"),]  )
nsigma <- nrow(fit$parFixed[endsWith(row.names(fit$parFixed),".err"),]  )
nomega <- length(fit$omega[fit$omega > 0])
          
corr <- fit$cor
diag(corr) <- 0
corr <- abs(corr)
condNum <- fit$conditionNumberCor
messages <- fit$runInfo 
messages <- str_remove_all(messages, fixed('"'))
json <- list(GOF = fit$objDf,
            ntheta = ntheta,
            nomega = nomega,
            nsigma = nsigma,
            maxCorr = max(corr),
            condNum = condNum,
            messages = messages)
clean_path <- normalizePath(getwd(), winslash = "/", mustWork = FALSE)
path <- unlist(strsplit(clean_path, "/"))
outFileName <- paste0("NLMXR_",paste0( tail(path,2),collapse = "_"),".JSON")
Out <- jsonlite::toJSON(json)
writeLines(Out, con = outFileName)
"""
        return control, "##", bands
    @staticmethod
    def add_comment(comment: str, control: str) -> str:
        """
        Add a comment to the control
        """

        return control + f";; {comment}"

    @staticmethod
    def cleanup(run_dir: str, file_stem: str):
        """
        | Deletes all unneeded files after run.
        | By default, key files (.lst, .xml, .mod) are retained.
          If :mono_ref:`remove_run_dir <remove_run_dir_options_desc>` is set to ``true`` then
          entire :mono_ref:`run_dir <model_run_dir>` is deleted.
        """

        if options.remove_run_dir:
            try:
                utils.remove_dir(run_dir)
            except OSError:
                log.error(f"Cannot remove folder {run_dir} in call to cleanup")
        else:
            try:
                utils.remove_dir(os.path.join(run_dir, 'temp_dir'))
            except OSError:
                pass

            files_to_delete = dict.fromkeys(glob.glob('*', root_dir=run_dir))

            for file in options.keep_files + ['']:
                files_to_delete.pop(file, None)

            for ext in options.keep_extensions + ['mod', 'lst', 'ext', 'grd', 'xml', 'cor', 'cov', 'coi', 'phi', 'shk']:
                files_to_delete.pop(f'{file_stem}.{ext}', None)

            if os.path.exists(os.path.join(run_dir, 'FSTREAM')):
                with open(os.path.join(run_dir, 'FSTREAM'), 'r') as fstream:
                    text = fstream.read()

                    matches = re.findall(r'^TABL\s+(\S+)', text, flags=re.RegexFlag.MULTILINE)

                    for occ in matches:
                        files_to_delete.pop(occ, None)

            for f in files_to_delete:
                try:
                    os.remove(os.path.join(run_dir, f))
                except OSError:
                    pass

        return

    @staticmethod
    def get_model_run_commands(run: ModelRun) -> list:
        run_dir = run.run_dir


        return [
            {
                'command': [options.rscript_path, run.control_file_name],
                'dir': run.run_dir,
                'timeout': options.model_run_timeout
            }
        ]

    @staticmethod
    def get_stem(generation, model_num) -> str:
        return f'NLMXR_{generation}_{model_num}'

    @staticmethod
    def get_file_names(stem: str):
        return stem + ".R", stem + ".JSON", stem + ".out"

    @staticmethod
    def get_final_file_names():
        return 'FinalControlFile.R', 'FinalResultFile.out'

    @staticmethod
    def read_data_file_name(control_file_name: str) -> list:
        dataline = []
        with open(control_file_name, 'r') as f:
            for line in f:
                if "#" in line: # remove comments
                    pos = line.index(";")
                    line = line[:pos]
                match = re.search(
                    r'dataFile\s*<?-\s*["\']?([^"\'\s]+)|dataFile\s*=\s*["\']?([^"\'\s]+)',line, re.IGNORECASE )
                if match:
                    dataline = [next(g for g in match.groups() if g is not None)]
                    break
            if not dataline:
                log.message("dataFile not defined in control file")
            else:
                return dataline

        return dataline


    @staticmethod
    def read_results(run: ModelRun) -> bool:
        success = covariance = correlation = False
        ofv = condition_num = options.crash_value

        res = run.result
        res_file = os.path.join(run.run_dir, run.file_stem + ".JSON")

        if not os.path.exists(res_file):
            return False

        corr_th = options.CORRELATION_THRESHOLD

        try:
            with open(res_file, "r", encoding="utf-8") as file:
                output = json.load(file)
            theses_messages = output.get('messages')
           # messages = NLMXREngineAdapter.get_error_messagesNMXR(NLMXREngineAdapter)
            compart_messages = NLMXREngineAdapter.get_error_messages_nlmxr(theses_messages)
            success = True
            res.success = success
            res.covariance = covariance
            res.correlation = output['maxCorr'][0]
            res.ofv =  output['GOF'][0]['OBJF']
            res.condition_num = output['condNum'][0]
            res.estimated_theta_num = output['ntheta'][0]
            res.estimated_omega_num = output['nomega'][0]
            res.estimated_sigma_num = output['nsigma'][0]
            return True

        except:
            pass

        return False

    @staticmethod
    def read_model(run: ModelRun) -> bool:
     ##      don't need to read model for nlmxr
        pass
        return True

    @staticmethod
    def can_omega_search(template_text: str) -> tuple:
        """
        Tell if it's possible to perform omega search with current template

        If submatrices are already defined with any BLOCK or DIAG, can't do omega_search
        """

        lines = template_text.splitlines()

        omega_starts = [idx for idx, element in enumerate(lines) if re.search(r'^\$OMEGA', element)]

        if not omega_starts:
            return False, 'No omega blocks.'

        for this_start in omega_starts:
            # if FIX (fix) do not add off diagonals
            rest_of_text = lines[this_start:]
            next_block_start = [idx for idx, element in enumerate(rest_of_text[1:]) if re.search(r'^\$', element)]

            if next_block_start is None:
                next_block_start = len(rest_of_text)
            else:
                next_block_start = next_block_start[0]

            this_omega_ends = next_block_start + this_start + 1

            cur_block = remove_comments(lines[this_start:this_omega_ends]).splitlines()

            for line in cur_block:
                match = re.search(r'\b(BLOCK|DIAG|SAME|FIX)\b', line.upper())
                if match is not None:
                    return False, f"{match.group(1)} omega structure is not compatible with omega search."

        return True, ''

    @staticmethod
    def get_omega_search_pattern() -> str:
        """
        """

        return r'\$OMEGA.*?;\s*search\s+band\b'

    @staticmethod
    def remove_comments(text: str) -> str:

        return remove_comments(text)


def _read_file(file: str, run_dir: str) -> str:
    log_file = os.path.join(run_dir, file)

    if not os.path.exists(log_file):
        return ''

    with open(log_file) as file:
        return file.read()


def _file_to_lines(file_name: str):
    if os.path.exists(file_name):
        with open(file_name, 'r') as file:
            return file.readlines()

    return []


def _get_non_inf_tokens(tokens: dict, phenotype: OrderedDict):
    """
    Looks at the token set to see if it contains OMEGA/SIGMA/THETA/ETA/EPS or ERR, if so it is influential.
    If not (e.g., the token is empty) it is non-influential.
    """

    token_set_num = 0
    non_influential_tokens = [False] * len(tokens)

    for key, val in tokens.items():
        token_set = val[phenotype[key]]

        for token in token_set:
            trimmed_token = remove_comments(token)

            if "THETA" in trimmed_token or "OMEGA" in trimmed_token or "SIGMA" in trimmed_token \
                    or "ETA(" in trimmed_token or "EPS(" in trimmed_token or "ERR(" in trimmed_token:
                # doesn't contain parm, so can't contribute to non-influential count
                non_influential_tokens[token_set_num] = True
                break

        token_set_num += 1

    return non_influential_tokens


def _get_block(start, fcon, fixed=False):
    # how many lines? find next RNBL
    rnbl_block = fcon[start:]
    rest_of_block = fcon[(1 + start):]
    next_start = [bool(re.search("^RNBL", n)) for n in rest_of_block]

    if any(next_start):
        rnbl_start_lines = [i for i, x in enumerate(next_start) if x][0]  # RNBL lines
        this_block = rnbl_block[:(rnbl_start_lines + 1)]
    else:
        next_start = [bool(re.search(r"^\S+", n)) for n in rest_of_block]
        next_start = [i for i, x in enumerate(next_start) if x][0]  # RNBL lines
        this_block = rnbl_block[:(next_start + 1)]

    # if next_start:
    this_block = " ".join(this_block)

    if fixed:
        # remove 1 i position 7
        this_block = list(this_block)
        this_block[7] = ' '
        this_block = "".join(this_block)

    this_block = this_block[4:].strip().replace("\n", ",")
    this_block = this_block.split(",")

    # convert to float
    this_block = [float(a) for a in this_block]

    # have to remove any 0's they will be 0's for band OMEGA
    this_block = [i for i in this_block if i != 0]

    return len(this_block)


def _not_empty_line(line: str) -> bool:
    return line and remove_comments(line) != ''


def get_variable_block(template_text, key) -> list:
    code = _get_full_block(template_text, key)

    lines = list(filter(_not_empty_line, code))

    var_block = []

    # how many $ blocks - assume only 1 (for now??)

    for line in lines:
        if re.search(r"{.+}|;\s*\w+", line) is not None:
            var_block.append(line)

    return var_block


def _get_full_block(code, key):
    nkeys = code.count(key)
    # get the block from NONMEM control/template
    # e.g., $THETA, even if $THETA is in several sections
    # were key is $THETA,$OMEGA,$SIGMA
    block = ""
    start = 0
    full_block = []

    for _ in range(nkeys):
        start = code.find(key, start)
        end = code.find("$", start + 1)
        block = block + code[start: end] + '\n'
        start = end
        # remove blank lines, and trim

    lines = block.splitlines()
    full_block.extend(lines)

    return full_block


def _check_for_prior(template_text: str):
    pass


def _check_for_multiple_probs(template_text: str):
    # can't have multiple problems, issues with counting $OMEGA and
    # putting all $OMEGA at end of control
    # next version, put $OMEGAs back in original place?
    pass

def set_omega_bands(control: str, band_width: list, mask_idx: list) -> tuple:
    """
    Removes ALL existing omega blocks from control, then inserts a series of $OMEGAs. These will be unchanged
    if the source is BLOCK or DIAG. If it is not specified BLOCK or DIAG (and so is by default DIAG), will convert
    to BLOCK with the number of bands specified in the model code.
    Will then split up the OMEGA matrix into sub matrices (individual $OMEGA block) based on omega_band_pos

    :param control: existing control file
    :type control: str

    :param band_width: require band widths
    :type band_width: list

    :param mask_idx: require array of 0|1 whether to continue the omega block into the next one
    :type mask_idx: ndarray

    :return: modified control file
    :rtype: str
    """
    # cut out all $OMEGA block, just put all at th end

    control_list = control.splitlines()
    lines = control_list
    omega_starts = [idx for idx, element in enumerate(lines) if re.search(r"^\$OMEGA", element)]
    omega_ends = []
    omega_blocks = []
    temp_final_control = []
    not_omega_start = 0
    band_arr = []

    for this_start in omega_starts:
        # if FIX (fix) do not add off diagonals
        rest_of_text = lines[this_start:]
        next_block_start = [idx for idx, element in enumerate(rest_of_text[1:]) if re.search(r"^\$", element)]

        if next_block_start is None:
            next_block_start = len(rest_of_text)
        else:
            next_block_start = next_block_start[0]

        this_omega_ends = next_block_start + this_start + 1
        omega_ends.append(this_omega_ends)
        omega_blocks.append(lines[this_start:this_omega_ends])
        temp_final_control.extend(lines[not_omega_start:this_start])
        not_omega_start = this_omega_ends
    # and the last one
    # get next block after $OMEGA

    temp_final_control.extend(lines[not_omega_start:])

    final_control = "\n".join(temp_final_control)

    omega_idx = 0

    for n, start in enumerate(omega_blocks):
        if re.search(r'.*?;\s*search\s+band\b', start[0], re.IGNORECASE) is None:  # $OMEGA should be first line
            final_control += "\n" + '\n'.join(str(x) for x in start)
            continue

        diag_block = get_omega_block(start[1:])

        max_len = options.max_omega_search_lens[omega_idx]

        bands = get_bands(diag_block, band_width[omega_idx], mask_idx[omega_idx], max_len)

        band_start = 0

        for band, block_size in bands:
            if len(band) == 0:
                continue

            # and add $OMEGA to start
            if block_size == 0:
                final_control += "\n" + "$OMEGA  ;; block omega searched for bands\n"
            else:
                final_control += "\n" + "$OMEGA BLOCK(" + str(block_size) + ") ;; block omega searched for bands\n"

                band_arr.append(f"([{n + 1}]{band_start}, {len(band)}: {band_width[omega_idx]})")

            band_start += len(band)
            this_rec = 0

            for i in band:
                final_control += " ".join(map(str, np.around(i[:(this_rec + 1)], 7))) + " \n"

                this_rec += 1

        if options.individual_omega_search:
            omega_idx += 1

    return final_control, band_arr


def register():
    register_engine_adapter('nlmxr', NLMXREngineAdapter())


register()
