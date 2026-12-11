from defeater_explanations.utils import *
import scipy.stats

# A set R of two or more nodes is checked with one propagation that gives the joint Pr(H, R | e), if this table has at
# most JOINT_MAX entries; otherwise with one propagation per value r of R, as for single nodes
JOINT_MAX = 10 ** 7


def map_dependence_joint(bn, set_R, ev_vars, hyp_vars, y, return_jsd=False):
    """map_dependence from one propagation: Pr(H, R | e) gives Pr(h, r | e) for all values h and r at once, and
    comparing Pr(h, r | e) with Pr(h*, r | e) is the same as comparing Pr(h | r, e) with Pr(h* | r, e). Only values r
    with Pr(r | e) > 0 are considered (Definition 1). With return_jsd, the JSD is the maximum over all these r."""
    hyp_vars, set_R = list(hyp_vars), list(set_R)
    names = hyp_vars + set_R
    dims_h = [bn.variableFromName(h).domainSize() for h in hyp_vars]
    joint = potential_to_array(map_query(bn, ev_vars=ev_vars, hyp_vars=names), names).reshape(int(np.prod(dims_h)), -1)
    p_h = joint.sum(axis=1) / joint.sum()                       # Pr(H | e)
    joint = joint[:, joint.sum(axis=0) > 0]                     # columns: values r with Pr(r | e) > 0
    h_star = int(np.ravel_multi_index([int(y[h]) for h in hyp_vars], dims_h))
    relevant = bool(np.any(joint.max(axis=0) > (1 + TOL) * joint[h_star]))
    if not return_jsd:
        return relevant
    cond = joint / joint.sum(axis=0)                            # Pr(H | r, e), one column per r
    m = (p_h[:, None] + cond) / 2
    jsd = float(np.max((scipy.stats.entropy(p_h[:, None], m) + scipy.stats.entropy(cond, m)) / 2)) if cond.size else 0.0
    return relevant, jsd


# False if R is irrelevant/MAP-independent
# With return_jsd=True, also returns the maximum JSD between Pr(H | e) and Pr(H | e, r) over the value
# assignments r examined. The search stops at the first r that changes the MAP, unless full_jsd=True: then
# all r are examined and the JSD is the maximum over all of them
def map_dependence(bn, set_R, ev_vars, hyp_vars, hyp_vars_assign=None, hyp_posterior=None, return_jsd=False,
                   full_jsd=False):    # Check which are the supplementary (missing) variables
    variables = bn.names()
    supp_vars = []
    for var in variables:
        if var not in list(ev_vars.keys()) and var not in hyp_vars:
            supp_vars.append(var)
    # Check if R in unobserved
    # print(supp_vars)
    for R in set_R:
        if R not in supp_vars:
            raise Exception("The variable", R, "is in the set R but is not a supplementary node")
    y = hyp_vars_assign
    posterior = hyp_posterior
    if y is None:
        # Perform a MAP-query and get the argmax from the posterior.
        # Check if a posterior for P(H|e) was provided
        if hyp_posterior is None:
            posterior = map_query(bn, ev_vars=ev_vars, hyp_vars=hyp_vars)
            y = posterior.argmax()[0][0]
        else:
            y = posterior.argmax()[0][0]
    # Sets of two or more nodes: one propagation for all values r (same decisions as the loop below)
    names = list(hyp_vars) + list(set_R)
    if len(set_R) > 1 and np.prod([bn.variableFromName(v).domainSize() for v in names], dtype=float) <= JOINT_MAX:
        return map_dependence_joint(bn, set_R, ev_vars, hyp_vars, y, return_jsd)
    # Obtain domain of R
    omega_R = omega(set_R, bn=bn)
    # Definition 1 only considers values r with Pr(r | e) > 0; pyAgrum does not always reject the others as evidence
    p_r = potential_to_array(map_query(bn, ev_vars=ev_vars, hyp_vars=list(set_R)), list(set_R))
    # For each value assignment r in omega(R)
    jsd = 0
    dependent = False
    for value_assignment_r in omega_R:
        if not p_r[tuple(bn.variableFromName(R).index(v) for R, v in zip(set_R, value_assignment_r))] > 0:
            continue
        # Fill in values
        ev_vars_alt = ev_vars.copy()
        for i, value in enumerate(value_assignment_r):
            ev_vars_alt[set_R[i]] = value
        # print(instance)
        # print(instance_alt)
        # Inference with evidence and r
        posterior_alt = None
        try:
            posterior_alt = map_query(bn, ev_vars=ev_vars_alt, hyp_vars=hyp_vars)
        except:
            continue
        y_alt = posterior_alt.argmax()[0][0]
        # Check if we need to compute the jsd divergence between P(H|e) and P(H|e,r)
        if return_jsd:
            jsd = max(jsd, JSD(posterior, posterior_alt))
        # Comparar con prediccion de instance
        # h* is only replaced if another value is more probable by more than the margin TOL: on an exact tie
        # argmax() may list the other value first, but the MAP explanation has not changed
        inst = gum.Instantiation(posterior_alt)
        inst.fromdict(y)
        if y != y_alt and posterior_alt.argmax()[1] > (1 + TOL) * posterior_alt.get(inst):
            if return_jsd and full_jsd:
                dependent = True
                continue
            elif return_jsd :
                return True, jsd
            else:
                return True
    if return_jsd:
        return dependent, jsd
    else:
        return False


def map_independence(bn, set_R, ev_vars, hyp_vars, hyp_vars_assign=None, hyp_posterior=None, return_jsd=False):
    if return_jsd:
        mapd, jsd = map_dependence(bn, set_R, ev_vars, hyp_vars, hyp_vars_assign=hyp_vars_assign,
                                   hyp_posterior=hyp_posterior, return_jsd=True)
        return (not mapd, jsd)
    else:
        return not map_dependence(bn, set_R, ev_vars, hyp_vars, hyp_vars_assign=hyp_vars_assign,
                                  hyp_posterior=hyp_posterior, return_jsd=False)
