"""Use a detected card box to find and fit the four OUTER card edges."""
import cv2
import numpy as np

from .images import order_corners, resize_card, warp_card


def _rotate(image, angle):
    rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if angle not in (0, *rotations):
        raise ValueError("Rotation must be 0, 90, 180 or 270 degrees.")
    return cv2.rotate(image, rotations[angle]) if angle else image.copy()


def _fit_outer_lines(points, contour):
    """Fit the straight middle of each edge, excluding rounded corner arcs."""
    lines = []
    samples = np.asarray(contour, np.float32).reshape(-1, 2)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        direction = b-a
        length = np.linalg.norm(direction)
        unit = direction/max(length, 1)
        delta = samples-a
        along = delta@unit/length
        distance = np.abs(delta[:, 0]*unit[1]-delta[:, 1]*unit[0])
        selected = samples[(along > .12) & (along < .88) &
                           (distance < max(4, .012*length))]
        if len(selected) < 12:
            return points
        vx, vy, x, y = cv2.fitLine(selected, cv2.DIST_HUBER, 0, .01, .01).ravel()
        lines.append((np.array([x, y]), np.array([vx, vy])))
    corners = []
    for i in range(4):
        p, u = lines[i-1]
        q, v = lines[i]
        system = np.column_stack((u, -v))
        if abs(np.linalg.det(system)) < .2:
            return points
        corners.append(p + np.linalg.solve(system, q-p)[0]*u)
    refined = np.float32(corners)
    if np.max(np.linalg.norm(refined-points, axis=1)) > .04*np.max(np.ptp(points, axis=0)):
        return points
    return refined


def _line_quads(gray, expected):
    """Recover edges even when a finger/background joins the card contour."""
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if segments is None:
        return []
    extent = expected[2:]-expected[:2]
    lines = []
    for segment in segments.reshape(-1,4):
        a,b = segment.reshape(2,2)
        length = np.linalg.norm(b-a)
        mid = (a+b)/2
        if length < .18*min(extent) or (mid < expected[:2]-.08*extent).any() or (mid > expected[2:]+.08*extent).any():
            continue
        u = (b-a)/length
        if any(abs(np.dot(u,v))>.995 and abs(u[0]*(p-a)[1]-u[1]*(p-a)[0])<4 for p,v,_ in lines):
            continue
        lines.append((a,u,length))
    lines = sorted(lines,key=lambda x:x[2],reverse=True)[:55]
    pairs = []
    for i,(p,u,length) in enumerate(lines):
        for q,v,other in lines[i+1:]:
            separation = abs(u[0]*(q-p)[1]-u[1]*(q-p)[0])
            if abs(np.dot(u,v))>.978 and .4*min(extent)<separation<1.25*max(extent):
                pairs.append(((p,u),(q,v),length+other))
    pairs = sorted(pairs,key=lambda x:x[2],reverse=True)[:65]
    result = []
    for i,(a,b,_) in enumerate(pairs):
        for c,d,_ in pairs[i+1:]:
            if abs(np.dot(a[1],c[1]))>.42:
                continue
            points = []
            for (p,u),(q,v) in ((a,c),(a,d),(b,d),(b,c)):
                matrix = np.column_stack((u,-v))
                if abs(np.linalg.det(matrix))<.4:
                    break
                points.append(p+np.linalg.solve(matrix,q-p)[0]*u)
            if len(points)==4:
                result.append(order_corners(np.float32(points)))
    return result


def _quad_score(points, expected, shape):
    extent = expected[2:]-expected[:2]
    box = np.r_[points.min(0),points.max(0)]
    error = np.abs(box-expected)/np.tile(extent,2)
    if error.max()>.14 or error.mean()>.085:
        return None
    sides=np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)
    a,b=(sides[0]+sides[2])/2,(sides[1]+sides[3])/2
    if not .45<min(a,b)/max(a,b)<.9:
        return None
    area=cv2.contourArea(points)/np.prod(extent)
    if not .57<area<1.4 or not cv2.isContourConvex(points):
        return None
    if (points.min(0)<2).any() or (points.max(0)>np.array(shape[1::-1])-3).any():
        return None
    return 1-error.mean()*4+min(area,1)*.2


def refine_outer_corners(crop, expected):
    scale = min(1., 1500/max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.createCLAHE(2., (8, 8)).apply(gray)
    expected = np.asarray(expected)*scale
    extent = expected[2:]-expected[:2]
    target_area = np.prod(extent)
    candidates = []
    edges = cv2.Canny(blurred, 20, 65)
    for source in (blurred, cv2.GaussianBlur(enhanced, (5, 5), 0)):
        for low, high in ((20, 65), (50, 140), (10, 35)):
            binary = cv2.Canny(source, low, high)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if cv2.contourArea(contour) < .55*target_area:
                    continue
                hull = cv2.convexHull(contour)
                for boundary in (hull, contour):
                    for epsilon in (.012, .015, .02, .025, .03, .04, .045):
                        polygon = cv2.approxPolyDP(boundary, epsilon*cv2.arcLength(boundary, True), True)
                        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                            continue
                        points = order_corners(polygon)
                        box = np.r_[points.min(0), points.max(0)]
                        error = np.abs(box-expected)/np.tile(extent, 2)
                        # All FOUR sides must reach the detected boundary. A large
                        # inner text/artwork panel is not sufficient evidence.
                        if error.max() > .14 or error.mean() > .085:
                            continue
                        sides = np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1)
                        a, b = (sides[0]+sides[2])/2, (sides[1]+sides[3])/2
                        if not .45 < min(a,b)/max(a,b) < .9:
                            continue
                        area = cv2.contourArea(points)/target_area
                        if not .57 < area < 1.4:
                            continue
                        # A crop/image border must not masquerade as a card edge.
                        if (points.min(0) < 2).any() or (points.max(0) > np.array(small.shape[1::-1])-3).any():
                            continue
                        fitted = _fit_outer_lines(points, contour)
                        if not cv2.isContourConvex(fitted):
                            continue
                        score = 1-error.mean()*4 + min(area, 1)*.2
                        candidates.append((score, fitted))
                        break
    # Long edges remain useful when no complete contour survives occlusion.
    edge_distance=cv2.distanceTransform(255-cv2.Canny(blurred,20,65),cv2.DIST_L2,3)
    for points in _line_quads(blurred,expected):
        score=_quad_score(points,expected,small.shape)
        if score is None:
            continue
        support=[]
        for a,b in zip(points,np.roll(points,-1,axis=0)):
            samples=a+(b-a)*np.linspace(.1,.9,60)[:,None]
            samples=np.rint(samples).astype(int)
            support.append(np.mean(edge_distance[samples[:,1],samples[:,0]]<2.5))
        if min(support)>=.45 and np.mean(support)>=.7:
            candidates.append((score+.12*np.mean(support),points))
    if not candidates:
        return None, small, gray, edges
    points = max(candidates, key=lambda c: c[0])[1]
    return points/scale, small, gray, edges


def detected_geometry(image: np.ndarray, box, confidence: float, rotation=0) -> dict:
    coords = np.asarray(box, dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        raise ValueError("Invalid detected card coordinates.")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.rint(coords).astype(int)
    x1, x2 = np.clip([x1, x2], 0, w)
    y1, y2 = np.clip([y1, y2], 0, h)
    if x2-x1 < 20 or y2-y1 < 20:
        raise ValueError("Move the card closer to the camera.")
    dx, dy = round((x2-x1)*.09), round((y2-y1)*.09)
    a, b, c, d = max(0,x1-dx), max(0,y1-dy), min(w,x2+dx), min(h,y2+dy)
    crop = _rotate(image[b:d,a:c], rotation)
    # Rotate the expected rectangle alongside the padded image.
    mask = np.zeros((d-b,c-a), np.uint8)
    mask[y1-b:y2-b,x1-a:x2-a] = 255
    yy, xx = np.where(_rotate(mask, rotation))
    expected = [xx.min(), yy.min(), xx.max()+1, yy.max()+1]
    points, outline, gray, edges = refine_outer_corners(crop, expected)
    scale = min(1.,1500/max(crop.shape[:2]))
    verified = points is not None
    if verified:
        # Warp ONCE from original-resolution pixels, never from the downsampled
        # edge-search image. Keep a separate small image for ORB retrieval.
        high = warp_card(crop, points, preserve_resolution=True)
        shown = points*scale
        cv2.polylines(outline,[shown.astype(np.int32)],True,(53,230,163),3)
        for point in shown:
            cv2.circle(outline,tuple(point.astype(int)),5,(0,200,255),-1)
        method = "YOLO + outer-edge line fitting + high-resolution perspective warp"
    else:
        high = _rotate(image[y1:y2,x1:x2], rotation)
        if high.shape[1] > high.shape[0]:
            high = cv2.rotate(high,cv2.ROTATE_90_CLOCKWISE)
        high = high.copy()
        ex1,ey1,ex2,ey2 = np.rint(np.array(expected)*scale).astype(int)
        cv2.rectangle(outline,(ex1,ey1),(ex2-1,ey2-1),(53,230,163),3)
        method = "YOLO bounding-box crop · perspective unverified"
    return dict(card=resize_card(high),high_resolution_card=high,outline=outline,
                gray=gray,edges=edges,corners=points.tolist() if verified else None,
                corner_coordinate_space="Rotated, padded detector crop (original pixels)",
                crop_size=[int(high.shape[1]),int(high.shape[0])],
                method=method,perspective_verified=verified,
                detector=dict(name="Custom YOLO11n",label="card_front",confidence=float(confidence),
                              box=[int(v) for v in (x1,y1,x2,y2)]))


def photo_geometry(image, detector, confidence=.35):
    """Use the same detector-guided refinement for uploads and camera captures."""
    detections = detector.detect(image, confidence)
    if detections:
        best = max(detections, key=lambda d: d.confidence)
        return detected_geometry(image, best.box, best.confidence)
    from .images import rectify
    geometry = rectify(image, "photo")
    geometry["detector"] = dict(name="Custom YOLO11n", detected=False)
    geometry["method"] = "Contour fallback (YOLO did not detect a card): " + geometry["method"]
    return geometry
