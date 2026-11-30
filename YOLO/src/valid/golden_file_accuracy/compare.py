for g, t in pairs: #same image on both sides
    #each row of a detection tensor: x1, y1, x2, y2, confidence, class
    total_golden += len(g)
    total_test += len(t)
    if len(g) == 0 or len(t) == 0:
        continue

    iou = box_iou(g[:, :4], t[:, :4]) #overlap between every golden reference box and every test box
    #NOTE: one to one matching, each test box can only be matched to ONE reference box (best overlaps first)
    #      before, two reference boxes could both claim the same test box, which made accuracy look higher than it was
    candidates = []
    for a in range(len(g)):
        for b in range(len(t)):
            if g[a, 5] == t[b, 5] and iou[a, b].item() >= 0.5: #same class and at least 50% overlap
                candidates.append((iou[a, b].item(), a, b))
    candidates.sort(reverse = True) #best overlaps get matched first
    used_g = set()
    used_t = set()
    for overlap, a, b in candidates:
        if a in used_g or b in used_t: #either box is already taken
            continue
        used_g.add(a)
        used_t.add(b)
        found += 1
        conf_diff = abs(g[a, 4] - t[b, 4]).item() #column 4 is the confidence score
        conf_diff_sum += conf_diff
        if conf_diff > conf_diff_max: #greedily check for new greatest confidence discrepancy
            conf_diff_max = conf_diff
    for a in range(len(g)):
        if a not in used_g and g[a, 4] < 0.3: #missed, and was borderline in the reference
            missed_borderline += 1
