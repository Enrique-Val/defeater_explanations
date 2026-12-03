from defeater_explanations.map_independence import *
from defeater_explanations.prunes import *
from defeater_explanations.utils import TOL, potential_to_array
import scipy.stats


def get_defeaters_brute_force(bn, ev_vars, hyp_vars, depth=np.inf):
    # Check which are the supplementary variables
    variables = bn.names()
    supp_vars = []
    for var in variables:
        if var not in list(ev_vars.keys()) and var not in hyp_vars:
            supp_vars.append(var)
    bn_pr = bn

    S = powerset(supp_vars, depth=depth)
    S.pop(0)
    # Divide by length
    S_split = []
    size = 0
    for i in S:
        if len(i) != size:
            size = size + 1
            S_split.append([])
        S_split[-1].append(i)

    # Variables to store relevant/irrelevant sets
    relevant_sets = []
    irrelevant_sets = []

    # Get the posterior and the argmax from the original MAP-query
    posterior = map_query(bn, ev_vars=ev_vars, hyp_vars=hyp_vars)
    y = posterior.argmax()[0][0]

    for i in range(0, len(S_split)):
        for j in S_split[i]:
            # If relevant
            # print(list(j))
            if map_dependence(bn_pr, set_R=list(j), ev_vars=ev_vars, hyp_vars=hyp_vars, hyp_vars_assign=y):
                relevant_sets.append(j)
            # If irrelevant
            else:
                irrelevant_sets.append(j)
    return relevant_sets, irrelevant_sets


# %%
def get_c_exp(bn, ev_vars, hyp_vars, hyp_vars_assign=None):
    if hyp_vars_assign is None:
        posterior = map_query(bn, ev_vars=ev_vars, hyp_vars=hyp_vars)
        hyp_vars_assign = posterior.argmax()[0][0]

    # Alternative. First compute P(H|e) and then P(e) and compute the product
    ie = gum.ShaferShenoyInference(bn)
    ie.addJointTarget(set(hyp_vars))
    ie.setEvidence(ev_vars)
    ie.makeInference()
    post = ie.jointPosterior(set(hyp_vars))

    # Compute P(e)
    inst = gum.Instantiation(post)
    inst.fromdict(hyp_vars_assign)
    return post / post.get(inst)


def get_defeaters_pgm(bn, ev_vars, hyp_vars, depth=np.inf, evaluate_singletons=False, competitor_bound=True):
    # Check which are the supplementary variables
    variables = bn.names()
    supp_vars = []
    for var in variables:
        if var not in list(ev_vars.keys()) and var not in hyp_vars:
            supp_vars.append(var)

    # Variables to store relevant/irrelevant sets
    relevant_sets = []
    irrelevant_sets = []

    # Delete the ones conditionally independent
    bn_pr = bn

    supp_vars_og = supp_vars
    tmp = supp_vars
    supp_vars = []
    dsep_by_ev = []

    for i in tmp:
        if bn_pr.isIndependent(i, hyp_vars, list(ev_vars.keys())):
            dsep_by_ev.append(i)
        else:
            supp_vars.append(i)

    if len(supp_vars) == 0:
        return [], [tuple(dsep_by_ev)]

    # supp vars contains variables that are not dsep at this point
    # supp_vars_og contains all supplementary nodes

    # Put first the vars in the Markov Blanket
    mb = set()
    for i in hyp_vars:
        mb = mb.union(gum.MarkovBlanket(bn_pr, i).nodes())
    mb_names = []
    for i in mb:
        mb_names.append(bn_pr.variable(i).name())
    tmp = supp_vars
    supp_vars = []
    for i in tmp:
        if i in mb_names:
            supp_vars.append(i)
    tmp = list_diff(tmp, supp_vars)
    supp_vars = supp_vars + tmp

    dsep_by_ev = tuple(dsep_by_ev)
    irrelevant_singletons = []
    if len(dsep_by_ev) > 0:
        irrelevant_sets.append(dsep_by_ev)
        irrelevant_singletons = list(dsep_by_ev)

    # Get the posterior and the argmax from the original MAP-query
    posterior = map_query(bn_pr, ev_vars=ev_vars, hyp_vars=hyp_vars)
    y = posterior.argmax()[0][0]

    if evaluate_singletons:
        h_star = list()
        # Value assignment y, but in a different format
        posterior_reorder = {k: posterior.argmax()[0][0][k] for k in hyp_vars}
        for key in posterior_reorder.keys():
            h_star.append(bn_pr.variableFromName(key).labels()[posterior_reorder[key]])
        h_star = tuple(h_star)

        c_exp = get_c_exp(bn_pr, ev_vars, hyp_vars, hyp_vars_assign=y)
        inst_c = gum.Instantiation(c_exp)

        to_prop = ev_vars.copy()
        to_prop.update(y)
        ie_max = propagate_evidence(bn_pr, to_prop, targets=supp_vars)
        # To check whether P(r|e) > 0
        ie_e = propagate_evidence(bn_pr, ev_vars, targets=supp_vars)
        post_max = {j: ie_max.posterior(j) for j in supp_vars}


        relevant_singletons = []
        for j in supp_vars:
            # Relevant if P(r|h*, e) = 0 and r is realistic, i.e., P(r|e) > 0
            if np.any((ie_max.posterior(j).toarray() == 0) & (ie_e.posterior(j).toarray() > 0)):
                relevant_sets.append((j,))
                relevant_singletons.append(j)
        tmp = list_diff(supp_vars, relevant_singletons)

        omega_h = omega(hyp_vars, bn=bn_pr)
        if competitor_bound:
            # Proposition prop:competitor: h_i can only overtake h* for a node j if c_i = log(Pr(h_i | e) / Pr(h* | e))
            # is larger than log Pr(r | h*, e) for some value r of j with Pr(r | e) > 0. Values of H are visited by
            # decreasing Pr(h_i | e), so once no candidate passes this test, no later value can either
            def c_value(h_i):
                inst_c.fromdict(dict(zip(hyp_vars, list(h_i))))
                return c_exp.get(inst_c)
            omega_h = sorted(omega_h, key=c_value, reverse=True)
            min_log_star = {}
            for j in tmp:
                p_star, p_e = post_max[j].toarray(), ie_e.posterior(j).toarray()
                min_log_star[j] = math.log(p_star[p_e > 0].min())
        for h_i in omega_h:
            if len(tmp) == 0:
                break
            if h_i == h_star:
                continue
            # print(h_i)
            # print(y)
            to_prop = ev_vars.copy()
            to_prop.update(dict(zip(hyp_vars, list(h_i))))

            inst_c.fromdict(to_prop)
            c_expon = c_exp.get(inst_c)
            if c_expon == 0:
                continue  # Pr(h_i | e) = 0: h_i cannot become the MAP, and <h_i, e> cannot be propagated
            else:
                c_i = math.log(c_expon)
                cand = [j for j in tmp if min_log_star[j] < c_i] if competitor_bound else tmp
                if not cand:
                    break  # competitor bound: no remaining value of H can overtake h* for any candidate
                ie = propagate_evidence(bn_pr, to_prop, targets=cand)


            for j in cand:
                post = None
                try:
                    post = ie.posterior(j)
                except:
                    continue
                inst_h = gum.Instantiation(post)
                # Addition: Relevant if P(r|h_i, e) = 0 or c_i + log(P(r|h_i, e)/P(r|h*, e)) > 0 or P(r|h*, e) = 0
                while not inst_h.end() and (post_max[j].get(inst_h) == 0 or post.get(inst_h) / post_max[j].get(inst_h) <= 0 or not math.log(
                        post.get(inst_h) / post_max[j].get(inst_h)) + c_i > TOL):
                    inst_h.inc()
                if not inst_h.end():
                    relevant_sets.append((j,))
                    relevant_singletons.append(j)
            # print(S_split[0])
            # print(relevant_singletons)
            tmp = list_diff(tmp, relevant_singletons)

        irrelevant_singletons = irrelevant_singletons + tmp
        for j in irrelevant_singletons:
            irrelevant_sets.append((j,))
    else:
        for i in supp_vars:
            # print(ev_vars, hyp_vars, [i])
            irrel = map_independence(bn_pr, set_R=[i], ev_vars=ev_vars, hyp_vars=hyp_vars)
            if irrel:
                irrelevant_singletons.append(i)
                irrelevant_sets.append((i,))
            else:
                relevant_sets.append((i,))

    if len(irrelevant_singletons) == 0 or depth == 1:
        return relevant_sets, irrelevant_sets

    S = powerset(irrelevant_singletons, depth=depth)
    S.pop(0)
    # Divide by length
    S_split = []
    size = 0
    for i in S:
        if len(i) != size:
            size = size + 1
            S_split.append([])
        S_split[-1].append(i)

    for j in irrelevant_singletons:
        S_split, irrelevant_sets = conditional_independence_prune(bn_pr, supp_vars, hyp_vars, ev_vars, (j,), S_split,
                                                                  irrelevant_sets, depth=depth)

    irrels = powerset(dsep_by_ev, depth)
    irrels.pop(0)
    for i in irrels:
        try:
            S_split[len(i) - 1].remove(i)
        except ValueError:
            pass  # do nothing!

    for i in range(1, len(S_split)):
        tmp = S_split[i]
        for j in tmp:
            if j not in S_split[i] :
                continue # Marked irrelevant by line 11
            # If relevant
            # print(list(j))
            if map_dependence(bn, set_R=list(j), ev_vars=ev_vars, hyp_vars=hyp_vars, hyp_vars_assign=y):
                relevant_sets.append(j)
                # Apply prune
                S_split, relevant_sets = decomposition_prune(j, S_split, relevant_sets)
            # If irrelevant
            else:
                irrelevant_sets.append(j)
                S_split, irrelevant_sets = conditional_independence_prune(bn_pr, supp_vars, hyp_vars, ev_vars, j,
                                                                          S_split, irrelevant_sets, depth)

    # Simplify irrelevant sets
    irrelevant_sets = sorted(irrelevant_sets, key=len)
    new_irrel_sets = []
    for i in range(0, len(irrelevant_sets)):
        subset_flag = False
        for j in range(len(irrelevant_sets) - 1, i, -1):
            if set(irrelevant_sets[i]).issubset(set(irrelevant_sets[j])):
                subset_flag = True
                break
        if not subset_flag:
            new_irrel_sets.append(irrelevant_sets[i])
    irrelevant_sets = new_irrel_sets

    return relevant_sets, irrelevant_sets


def hypothesis(bn, ev_vars, hyp_vars, depth=np.inf):
    # Check which are the supplementary variables
    variables = bn.names()
    supp_vars = []
    for var in variables:
        if var not in list(ev_vars.keys()) and var not in hyp_vars:
            supp_vars.append(var)

    # Leave out the nodes d-separated from H by E (irrelevant, with JSD 0). The network is not pruned with
    # prune_network: bn.erase() also removes the node from its children's CPTs, which changes the model
    bn_pr = bn
    dsep_by_ev = [i for i in supp_vars if bn.isIndependent(i, hyp_vars, list(ev_vars.keys()))]
    # print(dsep_by_ev)

    tmp = supp_vars
    supp_vars = []

    for i in tmp:
        if i not in dsep_by_ev:
            supp_vars.append(i)

    S = powerset(supp_vars, depth=depth)
    S.pop(0)
    # Divide by length
    S_split = []
    size = 0
    for i in S:
        if len(i) != size:
            size = size + 1
            S_split.append([])
        S_split[-1].append(i)

    # Variables to store relevant/irrelevant sets
    to_ret = []
    irr_ratio = []

    # Get the posterior and the argmax from the original MAP-query
    hyp_vars = list(hyp_vars)
    p_h = potential_to_array(map_query(bn, ev_vars=ev_vars, hyp_vars=hyp_vars), hyp_vars).ravel()
    h_star = np.argmax(p_h)

    for i in range(0, len(S_split)):
        if i < depth:
            irr = 0
            total = 0
            for j in S_split[i]:
                # One propagation gives Pr(H, R | e), and hence Pr(H | r, e) for every value r of R at once (same result
                # as map_dependence(..., return_jsd=True, full_jsd=True), which needs one propagation per value r and
                # whose JSD() compares toarray().ravel() of two potentials, i.e. assumes the same order of variables)
                names = hyp_vars + list(j)
                joint = potential_to_array(map_query(bn_pr, ev_vars=ev_vars, hyp_vars=names), names)
                joint = joint.reshape(len(p_h), -1)                # rows: values of H; columns: values r of R
                p_r = joint.sum(axis=0)
                cond = joint[:, p_r > 0] / p_r[p_r > 0]            # Pr(H | r, e) for the r with Pr(r | e) > 0
                relevant = bool(np.any(cond.max(axis=0) > (1 + TOL) * cond[h_star]))
                m = (p_h[:, None] + cond) / 2
                jsd = float(np.max((scipy.stats.entropy(p_h[:, None], m) + scipy.stats.entropy(cond, m)) / 2))
                mapd = (relevant, jsd)
                to_ret.append((mapd[0], mapd[1], len(j)))
                if not mapd[0]:
                    irr = irr + 1
                total = total + 1
            irr_ratio.append(irr / total)
    return to_ret, irr_ratio
