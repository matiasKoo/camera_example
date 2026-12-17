import warnings
import time
import cv2 as cv
import numpy as np
from numpy.polynomial.polynomial import Polynomial #lol
import matplotlib.pyplot as plt
#import matplotlib.ticker as tck
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import pdist, squareform
from jenkspy import JenksNaturalBreaks as jnb

import imgproc_test as imp

#params
db_eps = 0.05
db_min_samp = 10

# globals
looped_points_bool_mask = [] #mask for keeping track of clusters
bgr_dict = {
    "magenta" : (255, 0, 255),
    "orange" : (0, 140, 255),
    "cyan" : (255, 255, 0),
    "yellow" : (0, 255, 255),
    "blue" : (255,0,0),
    "white" : (255,255,255),
    "green" : (0,255,0),
    "red" : (0,0,255)
}

#### First measurements ####
# supposed to be 230cm, zero pan
#img_str = 'img/data/13_50_19_11_26-im_bw.png'
# 15 deg pan 
#img_str = 'img/data/13_55_19_11_26-im_bw.png'
# about 45 deg pan 
#img_str = 'img/data/14_00_19_11_26-im_bw.png'

#### Second measurements #### all at 230cm distance
# near perpendicular
#img_str = "img/data/26-12-08_13-42-im_bw.png"
# ~16 deg pan (= camera moved along circle perimeter corresponding to 16 deg sector)
#img_str = "img/data/26-12-08_13-54-im_bw.png"


#### Third measurements #### taken at 230cm distance, pan +-0, 22.5, 45.0, tilt 0,15.8, roll 0,45,90
# pan 0, tilt 0, roll 0
img_str = "img/data/26-12-09_09-39-im_bw.png"
# some other img
#img_str = "img/data/26-12-09_10-53-05-im_bw.png"

def draw_kps(mask,kp,kp_idx=None,c_bgr=(0,0,255),flag=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS):
    # draw only some indices
    # for some reason I pass indices as a separate variable instead of just slicing the kp arr itself
    if kp_idx is not None:
        try:
            len(kp_idx) #
            kp_sel = []
            #print(f"draw_kp() got indices:{type(kp_idx),kp_idx}")
            for i in range(len(kp_idx)):
                kp_sel.append(kp[kp_idx[i]])
        except TypeError:
            kp_sel = [kp[kp_idx]]
        
        #return cv.drawKeypoints(mask, kp_sel, np.array([]), c_bgr,flag)
        return cv.drawKeypoints(mask, kp_sel, np.array([]), c_bgr,flag)
        
    else:
        return cv.drawKeypoints(mask, kp, np.array([]), c_bgr,flag)
        

def close_figure(event):
    if event.key == 'escape' or event.key == 'enter':
        plt.close(event.canvas.figure)

def polar_to_poly(polars,dims):
    ret = []
    for i in range(len(polars)):
        rho = polars[i][0]
        theta = polars[i][1]

        b = rho/np.sin(theta)
        m = -np.cos(theta)/np.sin(theta)
        ret.append(Polynomial([b,m],domain=[0,dims[1]],window=[0,dims[1]]))

    return ret

def compute_dist(p1,p2):
    global looped_points_bool_mask
    # currently just does 1 point pair at a time
    # could be a bottleneck
    # regular distance, pythagoras my goat
    dist1 = np.linalg.norm(p1-p2)
    # "wrapped" distance
    theta_shift = p2[1]+1 if p2[1] < 0.5 else p2[1]-1
    p2_shift = np.array([-p2[0],theta_shift])
    dist2 = np.linalg.norm(p1-p2_shift)

    if dist1 > dist2:
        looped_points_bool_mask.append(True)
        return dist2
    else:
        looped_points_bool_mask.append(False)
        return dist1

def find_clusters(db,data):
    # using DBSCAN, find clusters from hough line data
    # problem: near-vertical line clusters dont form neat clusters
    # this is because of theta periodicity and rho sign flip around vertical lines 
    # seems solveable with a precomputed distance matrix
    # which is a N*N matrix for datasets size N, each cell holding distance between point Nx and Ny
    # this should be filled with a method that "wraps around" with mentioned edges
    # 1st try regular distance
    # need to also calculate distance to target shifted by pi AND with flipped rho sign?
    # also normalizing data seems necessary

    ro_min = np.min(data[:,0])
    ro_max = np.max(data[:,0])
    th_max = np.max(data[:,1])
    ro_max_abs = np.maximum(np.abs(ro_min),np.abs(ro_max))
    data_norm = np.zeros(np.shape(data))
    data_norm[:,0] = data[:,0]/ro_max_abs
    data_norm[:,1] = data[:,1]/th_max
    # sort of todo: below distance matrix calculations shouldn't manipulate globals
    # the globals create a bool mask for which data pairs "wrap" around
    # this is bad and easy to break, but it works for now
    distmat_start = time.perf_counter()
    distance_matrix = squareform(pdist(data_norm, metric=compute_dist))
    dbscan_start = time.perf_counter()
    db.fit_predict(distance_matrix)
    dbscan_end = time.perf_counter()
    print(f"~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\nDBSCAN/distance matrix performance:")
    print(f"distmat took: {(dbscan_start-distmat_start)*10**3:.4f}ms\nDBSCAN took: {(dbscan_end-dbscan_start)*10**3:.4f}ms\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    ret = dict((
        ("labels",db.labels_),
        ("core_samples",db.core_sample_indices_) #returns indices of non-noise
    ))
    
    return ret

def find_looped_clusters(clusters):
    global looped_points_bool_mask
    # the list is a global and the mask is easy to break, be advised
    loops_mat = squareform(np.array(looped_points_bool_mask,dtype=bool))
    #print("cluster labels:",type(clusters["labels"]),np.shape(clusters["labels"]),"\n",clusters["labels"])
    #print("cluster core samples:",clusters["core_samples"])
    #print(np.shape(loops_mat),"matrix of looped pts\n",loops_mat)

    # this returns two arrays, first one holds label of each cluster label
    # second one holds first index belonging in corresponding cluster in first arr
    unique_clusters = np.unique(clusters["labels"],True)

    # for each cluster that's not -1 label (noise):
    # check if distance to others with same label was looped
    # do this with loops_mat row corresponding to first index of clusterpoint
    # from this row take index of each element with same label
    # these indexes should then be referenced to the bool mask of looped dists
    # if any is found to be True (maybe too strict?), that label is "looped"

    # this should be done more elegant like, first pass at problem
    was_looped = []

    for i in range(len(unique_clusters[0])):
        #print("cluster label:",unique_clusters[0][i],"first idx:",unique_clusters[1][i])
        was_looped.append(False)
        if unique_clusters[0][i] >= 0: #-1 is noise
            for j in range(len(clusters["labels"])):
                if unique_clusters[0][i] == clusters["labels"][j]:
                    # here we get each index j of labeled cluster
                    # look at bool mask from first point to j to see if was looped
                    if loops_mat[unique_clusters[1][i]][j] == True and was_looped[i] == False:
                        was_looped[i] = True
                        #print("found looped dist at ",unique_clusters[1][i],j)

    return (unique_clusters[0],unique_clusters[1],was_looped)
                        
def shift_looped_pts(data,clusters,looped_labels):
    labeled_lines = np.asarray(list(zip(clusters["labels"],data[:,0],data[:,1])))
    #print(np.shape(labeled_lines),type(labeled_lines))
    #print(labeled_lines[0],print(type(labeled_lines[0][0])))
    shifted_pts = np.array(data)
    
    for i in range(len(looped_labels[0])):
        if looped_labels[0][i] >= 0: #-1 labels are noise
            if looped_labels[2][i] == True:
                # in this case looped labels[0][i] is the label of a looped group
                # do point shifting logic 
                idxs = np.nonzero(labeled_lines[:,0] == looped_labels[0][i])
                idxs = np.asarray(idxs[0])
                #print(np.shape(idxs),type(idxs))
                #print("looped group idxs",idxs,len(idxs))
                #print(len(shifted_pts[idxs]),shifted_pts[idxs])

                for j in range(len(idxs)):
                    #hard coded value because data is constrained 
                    #might cause problems later?
                    #for pts in looped group, shift pts with negative rho
                    #clusters at approx -rho(max),0 and rho(max),pi arent concerning
                    #this is because they represent lines out of picture
                    #so we can just shift theta vals by -pi for negative rho
                    if shifted_pts[idxs[j]][0] < 0:
                        shifted_pts[idxs[j]][0] = -1*shifted_pts[idxs[j]][0]
                        shifted_pts[idxs[j]][1] = shifted_pts[idxs[j]][1] - np.pi

    
    return np.c_[clusters["labels"],shifted_pts]

def centroids_calc(looped_labels,shifted_pts,dims):
    centroid_dict = dict()
    for i in range(len(looped_labels[0])):
        if looped_labels[0][i] >= 0: #-1 labels are noise
            idxs = np.nonzero(shifted_pts[:,0] == looped_labels[0][i])
            idxs = np.asarray(idxs[0])
            #calculate mean for indexed, shifted points
            #arithmetic mean:
            #print(len(shifted_pts[idxs,1:]),np.shape(shifted_pts[idxs,1:]))
            mean_arith = np.mean(shifted_pts[idxs,1:],axis=0)

            #print("arithmetic mean, group",looped_labels[0][i],":",mean_arith)
            # if mean for a looped group falls outside of scope, need to flip back
            # which means rho sign flip and theta + pi
            if mean_arith[0] > dims[1] or mean_arith[1] < 0 :
                mean_arith[0] = -mean_arith[0]
                mean_arith[1] = mean_arith[1] + np.pi
            centroid_dict.update({f"mean_arith_g{looped_labels[0][i]}":mean_arith})

            rect_pt_max = np.max(shifted_pts[idxs,1]),np.max(shifted_pts[idxs,2])
            rect_pt_min = np.min(shifted_pts[idxs,1]),np.min(shifted_pts[idxs,2])
            #print(rect_pt_max,rect_pt_min)
            mean_geom = np.mean((rect_pt_min,rect_pt_max),axis=0)
            #print(mean_geom)
            if mean_geom[0] > dims[1] or mean_geom[1] < 0 :
                mean_geom[0] = -mean_geom[0]
                mean_geom[1] = mean_geom[1] + np.pi
            centroid_dict.update({f"mean_geom_g{looped_labels[0][i]}":mean_geom})
    return centroid_dict

def kp_classify(jenks,kp_arr,mean_lines,dims): # assumes mean_lines shape (2,n,2)
    ret_groups = []
    for i in range(len(mean_lines)):
        lines = []
        kps_group_idx = []
        for j in range(len(mean_lines[i])): # convert from polars
            rho,theta = mean_lines[i,j]
            b = rho/np.sin(theta)
            m = -np.cos(theta)/np.sin(theta)
            lines.append(Polynomial([b,m],domain=[0,dims[1]],window=[0,dims[1]]))
        if len(lines) > 2:
            warnings.warn(f"more than 2 lines in {"arith"if i == 0 else "geom"}, cnt: {len(lines)}")
        
        # classify keypoints based on closest line
        for j in range(len(lines)):
            coefs=lines[j].convert().coef
            # square of distance d from x0,y0 to mx+b
            # d_sq = d**2 = (m*x0-y0+b)**2 / (m**2 + 1)
            d_sq = (coefs[1]*kp_arr[:,0] - kp_arr[:,1] + coefs[0])**2 / (coefs[1]**2 + 1)
            # logic to classify close points in kp_arr
            # k means, log to reduce outlier impact
            log_d = np.log1p(d_sq)
            sorted_idx = np.argsort(log_d)
            jenks.fit(log_d[sorted_idx])
            #get lower group
            min_label = np.min(jenks.labels_)
            min_group_idx = np.asarray(jenks.labels_ == min_label).nonzero()[0]
            kps_group_idx.append(sorted_idx[min_group_idx])

        if len(kps_group_idx) > 2:
            print(f"selecting most likely groups, more than 2 in {"arith" if i == 0 else "geom"}, count: {len(lines)}")
            # keep only 2 longest point groups 
            pts_len_arr = []
            for k in kps_group_idx:
                pts_len_arr.append(len(k))
                
            pts_len_arr = np.sort(np.asarray(pts_len_arr))
            longest = [pts_len_arr[-1],pts_len_arr[-2]]

            longest_groups = [[],[]]
            ctr = 0
            for _,x in enumerate(kps_group_idx):
                if ctr > 2:
                    warnings.warn("there are 3 or more point groups with length equal to the longest or second longest group!")
                else:
                    if len(x) >= longest[0]:
                        # is the longest group (at least)
                        longest_groups[0] = x
                        ctr += 1
                    elif len(x) >= longest[1]:
                        # is the second longest (at least)
                        longest_groups[1] = x
                        ctr += 1

            kps_group_idx = longest_groups

        # remove idx of the shared point to separate into its own category
        center = np.intersect1d(kps_group_idx[0],kps_group_idx[1])
        cent0,cent1 = (np.asarray(center == kps_group_idx[0]).nonzero()[0],np.asarray(center == kps_group_idx[1]).nonzero()[0])
        kps_group_idx[0] = np.delete(kps_group_idx[0],cent0)
        kps_group_idx[1] = np.delete(kps_group_idx[1],cent1)
        ret_groups.append([center,kps_group_idx[0],kps_group_idx[1]])

    return ret_groups

def data_mean_line_projection(pts): # projects sorted points to a mean line
    # put this in its own function though it is not going to be used atm

    # suuntavektori (heading vector? w/e its called its parallel to the line)
    # it is always (1,a) for a first degree polynomial
    # then make it into a unit vector by dividing it by its length
    # line y-intercept coordinate (0,b) is then subtracted from data
    # this is so we can treat (0,b) as origo
    # a unit vector starting from origo can be "stretched" to get a scalar that tells us which point is closest to a data
    # we dot product the shifted data points with the unit vector as the "stretching"
    # then multiplying the unit vector with the scalar and shifting back by adding (0,b) we get coordinates of the data projected on the line
    
    line = Polynomial.fit(pts[:,0],pts[:,1],1)
    b,a = line.convert().coef
    v = np.array([1,a])
    v_u = v / np.linalg.norm(v)
    p = np.array([0,b])
    p_t = pts - p
    s = np.dot(p_t,v_u)
    proj = p + np.outer(s,v_u)
    proj_sort_x = proj[proj[:,0].argsort()]
    proj_sort_y = proj[proj[:,1].argsort()]
    dists_proj_x = np.diff(proj_sort_x,axis=0)
    dists_proj_x = np.linalg.norm(dists_proj_x,axis=1)
    dists_proj_y = np.diff(proj_sort_y,axis=0)
    dists_proj_y = np.linalg.norm(dists_proj_y,axis=1)

    dists_proj = dists_proj_x if np.mean(dists_proj_x) < np.mean(dists_proj_y) else dists_proj_y
    print(f"Projected {"dists_proj_x" if np.median(dists_proj_x) < np.median(dists_proj_y) else "dists_proj_y"}:\t--------------------")
    print(f"PX:median: {np.median(dists_proj):.2f}px, mean: {np.mean(dists_proj):.2f}px")

    return proj

def pos_calc(kp,conts,lin_pol,lin_pts,dims,start_time=0,img=None):
    global looped_points_bool_mask
    global bgr_dict
    print("img dims:",dims)
    kp_arr = cv.KeyPoint.convert(kp)

    #print("kp:",np.shape(kp),type(kp))
    #print("kp[0]:",type(kp[0]),kp[0])
    #print("kp_arr:",np.shape(kp_arr),type(kp_arr))

    looped_points_bool_mask = []
    # polynomials might be unnecessary; just how I managed to plot this
    poly_hough_lines = polar_to_poly(lin_pol[:,1:],dims)
    db = DBSCAN(eps=db_eps,min_samples=db_min_samp,metric="precomputed")
    clusters = find_clusters(db,lin_pol[:,1:])
    looped_labels = find_looped_clusters(clusters)
    #print(looped_labels)
    shifted_pts = shift_looped_pts(lin_pol[:,1:],clusters,looped_labels)
    #print("shifted points:",np.shape(shifted_pts))
    #dict might be wrong type of return data, could just be 3d array?
    centroid_dict = centroids_calc(looped_labels,shifted_pts,dims)

    # layer = arith or geom, always len = 2
    # row = idx of line (half of dict len, always a multiple of 2)
    # col = rho/theta, always len = 2
    mean_lines=np.zeros((2,int(centroid_dict.__len__()/2),2))
    for key,value in centroid_dict.items():
        if "mean_arith" in key:
            mean_lines[0][int(key[-1])] = value[0],value[1]
        elif "mean_geom" in key:
            mean_lines[1][int(key[-1])] = value[0],value[1]

    jenks = jnb(2)
    kp_groups_idx = kp_classify(jenks,kp_arr,mean_lines,dims)
    print(f"group idx:\n{kp_groups_idx}")

    #print(f"kp_classify took:{(time.perf_counter()-loop_monster_start)*10**3:.4f}ms")
    
    
    #fig, axs_0 = plt.subplots(2,2,squeeze=True)
    #center_pt_ari = np.intersect1d(kp_group_idx[0],kp_group_idx[1])
    #center_pt_geom = np.intersect1d(kp_group_idx[2],kp_group_idx[3])
    #print(center_pt_ari,center_pt_geom)
    #if img is not None:
    #   imgs = []
    #   for i in range(len(kp_group_idx)):
    #       imgs.append(img)

    """
    for i in range(len(kp_group_idx)):
        sel_kps = kp_arr[kp_group_idx[i]]
        sorted_by_x = sel_kps[sel_kps[:,0].argsort()]
        sorted_by_y = sel_kps[sel_kps[:,1].argsort()]
        dists_x = np.linalg.norm(np.diff(sorted_by_x,axis=0),axis=1)
        dists_y = np.linalg.norm(np.diff(sorted_by_y,axis=0),axis=1)
        horizontal = True if np.mean(dists_x) < np.mean(dists_y) else False
        print(f"~~~~~~~~~~~~Line{i}, {"horizontal" if horizontal else "vertical"}~~~~~~~~~~~~")
        print(f"X-px: median: {np.median(dists_x):.2f}px, mean: {np.mean(dists_x):.2f}px")
        print(f"Y-px: median: {np.median(dists_y):.2f}px, mean: {np.mean(dists_y):.2f}px")
        
        #
        # image is possibly magnified
        # furthermore, the image is not taken in perfect control, meaning estimations are thrown off by this as well
        #
        # camera hfov is 31,1deg, vfov 23,5deg (diag fov 38,6)
        # the image plane is (roughly) 128 cm * 96 cm at 230cm distance
        # points on the target are roughly spaced 12,5 cm apart
        # the image plane is 320x240
        # meaning one pixel is h = 128cm/320=0,4cm (or v = 96cm/240 = 0,4 ofc)
        # testing is done at l = 230cm
        # 12,5 cm means 31,25px in turn
        #

        # for correctly ordered points mean should always be the smallest possible values
        # this is still probably not good in case of diagonal lines, should do some other way of classifying
        sorted_pts = sorted_by_x if horizontal else sorted_by_y
        dists = dists_x if horizontal else dists_y
        len_datas_cnt = len(dists)

        h_fov = 31.1*(np.pi/180)
        h_px_angle = h_fov / 320
        v_fov = 23.5*(np.pi/180)
        v_px_angle = v_fov / 240
        scale = 0.4
        total_len = np.linalg.norm(sorted_pts[0]-sorted_pts[-1])
        expected_len = 31.25*len_datas_cnt

        #tänne jonnekkin taulukointia, jossa valmiiksi laskettuna pikselileveyksiä
        #esim 200/230/185 jne

        print(f"Total len: {total_len:.2f}px, scaled: {total_len*scale:.2f}cm")
        print(f"Expected at 230: {expected_len}px/{12.5*len_datas_cnt}cm for {len_datas_cnt+1} points")
        ratio = expected_len/total_len
        print(f"Ratio: {ratio}")
        print(f"Distance based on ratio: {ratio*230:.2f}cm")

        # calculate axis tilt based on this?
        # cos a = total_len/expected_len (when middle point is exactly 230 away...)
        #if ratio >= 1: #measured len shorter than expected len
        tilt = np.acos(total_len/expected_len)
        #else: #measured len longer than expected len
        #    continue
        print(f"230 cm tilt would be: {tilt*(180/np.pi):.2f}deg")
        #probably another tautology type deal, but tilt is off expected value by about the amount of ratio
        print(f"ratio*tilt: {ratio*tilt*(180/np.pi):.2f}deg")
        # new distance to target can also be derived from new_dist = exp_len*exp_dist/new_len
        # painful naming convention
        estimated_dist = 31.25*230/np.mean(dists)
        print(f"Distance based on scale {estimated_dist:.2f}cm\n")
    """


    """
    kps_join_idx = np.unique(np.concat(kp_group_idx[:2]))
    points = kp_arr[kps_join_idx]
    center = np.intersect1d(kp_group_idx[0],kp_group_idx[1])

    pts_cent_idx0 = np.asarray(center == kp_group_idx[0]).nonzero()[0]
    pts_cent_idx1 = np.asarray(center == kp_group_idx[1]).nonzero()[0]
    
    points_proj0 = data_mean_line_projection(kp_arr[kp_group_idx[0]])
    points_proj1 = data_mean_line_projection(kp_arr[kp_group_idx[1]])
    center_mean = np.mean([points_proj0[pts_cent_idx0].flatten(),points_proj1[pts_cent_idx1].flatten()],axis=0)
    print("testing w/ projected data:")
    points_proj0 = np.delete(points_proj0,pts_cent_idx0,axis=0)
    points_proj1 = np.delete(points_proj1,pts_cent_idx1,axis=0)
    proj0_sort = points_proj0[points_proj0[:,0].argsort()]
    proj1_sort = points_proj1[points_proj1[:,0].argsort()]
    points_proj = np.vstack((center_mean,proj0_sort,proj1_sort))

 
    h0_diff_mean = np.mean(np.linalg.norm(np.diff(proj0_sort[:,0])))
    w0_diff_mean = np.mean(np.linalg.norm(np.diff(proj0_sort[:,1])))
    h1_diff_mean = np.mean(np.linalg.norm(np.diff(proj1_sort[:,0])))
    w1_diff_mean = np.mean(np.linalg.norm(np.diff(proj1_sort[:,1])))
    print(np.diff(proj0_sort[:,0]))
    print(np.diff(proj0_sort[:,1]))
    print(np.diff(proj1_sort[:,0]))
    print(np.diff(proj1_sort[:,1]))

    if h0_diff_mean < w0_diff_mean:
        print("set 0, vertical")
        print(len(proj0_sort))
        ideal_vecs = np.vstack((ideal_vecs,ideal_v_line))
    else:
        print("set 0, horizontal")
        print(len(proj0_sort))
        ideal_vecs = np.vstack((ideal_vecs,ideal_h_line))

    if h1_diff_mean < w1_diff_mean:
        print("set 1, vertical")
        print(len(proj1_sort))
        ideal_vecs = np.vstack((ideal_vecs,ideal_v_line))
    else:
        print("set 1, horizontal")
        print(len(proj1_sort))
        ideal_vecs = np.vstack((ideal_vecs,ideal_h_line))
    """
    
    # testing solving geometric transform
    # for now making an ideal "cross" of keypoints with 7 horizontal, 5 vertical
    # assuming a (240,320) image matrix, lets just say center is at 119,159
    # an ideal constellation with 31px = 12,5cm would be at ~232,63cm (without distortion)

    # making a mask of an "ideal" constellation 
    # consists of two sets of points (7 and 5 points), each set defines a line, shared point is also the intersection
    # points spaced 31 px apart (would result from 12,5cm spacing at 232cm distance without accounting for distortion)

    ideal_vecs = np.zeros((11,2),dtype=np.uint8)
    ideal_step = 31
    ideal_center = np.array(dims)/2-1

    # lines intersect at ideal_vecs[0] (119,159 in test case of 240x320)
    # 7 points spaced 31 px apart, all on the same horizontal line y = 119
    ideal_h = np.delete(np.arange(ideal_center[1]-(3*ideal_step),int(dims[1]/2)+1+(3*ideal_step),ideal_step),3)
    ideal_h = np.vstack((np.ones(len(ideal_h))*119,ideal_h)).transpose()
    # 5 points spaced 31 px apart with ideal_vecs[0][1] as the middle
    ideal_v = np.delete(np.arange(ideal_center[0]-(2*ideal_step),int(dims[0]/2)+1+(2*ideal_step),ideal_step),2)
    ideal_v = np.vstack((ideal_v,np.ones(len(ideal_v))*159)).transpose()

    ideal_vecs = np.vstack((ideal_center,ideal_h,ideal_v)).astype(np.uint8)
    print(ideal_center)
    print(ideal_h)
    print(ideal_v)
    print(ideal_vecs)

    kps_arith = []
    kps_geom = []
    ideals_list = [ideal_center.reshape((1,2)),ideal_h,ideal_v]

    for i,idxg in enumerate(kp_groups_idx):
        for j,kpg in enumerate(idxg):
            if len(kpg) != len(ideals_list[j]):
                print(f"index group length {len(kpg)} differs from expected {len(ideals_list[j])}")
                print(ideals_list[j])
                print(kpg)
                print(kp_arr[kpg])
                sorted = np.sort(kp_arr[kpg],axis=0)
                h_diff = np.diff(sorted[:,1])
                v_diff = np.diff(sorted[:,0])
                print(f"{h_diff}\n{v_diff}")
                #going to try out adding zeros/removing random point from mismatched set
                #the homography algo _should_ be able to filter outliers
                #it did not do very good, might be a problem with the parameters
                if len(kpg)<len(ideals_list[j]):
                    mod_set = np.vstack((kp_arr[kpg],np.zeros((len(ideals_list[j])-len(kpg),2))))
                else:
                    mod_set = np.zeros(len(ideals_list[j]))
                    mod_set = kp_arr[kpg[:len(ideals_list[j])]]

                sorted_set = np.sort(mod_set,axis=0)

                if i == 0:
                    kps_arith.append(sorted_set)
                elif i == 1:
                    kps_geom.append(sorted_set)

            else:
                sorted_set = np.sort(kp_arr[kpg],axis=0)
                if i == 0:
                    kps_arith.append(sorted_set)
                elif i == 1:
                    kps_geom.append(sorted_set)


    #for i,x in enumerate([kps_arith,kps_geom]):
    #    for j,y in enumerate(x):
    #        print(i,j,y)


    
    #kps_arith = kp_arr[kps_idx_arith]
    #kps_geom = kp_arr[kps_idx_geom]

    #points_ints = np.asarray([kp_groups_idx[0]],dtype=int)
    #print(points_ints)
    #ideal_vecs = np.asarray(ideal_vecs,dtype=int)
    #affine_mat,_ = cv.estimateAffine2D(ideal_vecs,points_proj)
    #affine_mat,_ = cv.estimateAffine2D(ideal_vecs,points)
    #affine_mat,inliers = cv.estimateAffine2D(ideal_vecs,points_proj,method=cv.LMEDS,confidence=0.89)
    #print(f"inliers: {inliers}")

    kps = np.asarray([
        x 
        for xs in kps_arith
        for x in xs
        ],dtype=np.float32) #should use logic to pick arithmetic or geometric mean, for now they're largely the same
    
    calib_pts = np.asarray(ideal_vecs,dtype=np.float32)
    calibs_int = np.asarray(ideal_vecs,dtype=np.uint8)
    kps_int = np.asarray(kps,dtype=np.uint8)

    if len(kps) != len(calib_pts):
        print("mismatch in detected keypoint group length")
        
    col_img = cv.cvtColor(np.zeros(dims,dtype=np.uint8),cv.COLOR_GRAY2BGR)
    #indexing is inconsistent and I'm tired
    col_img[calibs_int[:,0],calibs_int[:,1]] = bgr_dict["magenta"]
    col_img[kps_int[:,1],kps_int[:,0]] = bgr_dict["green"]

    cv.imshow("ideal=magenta/real=green",col_img)

    # indexing is still inconsistent
    calib_flip = np.column_stack((calib_pts[:,1],calib_pts[:,0]))
    trans_mat,outliers = cv.findHomography(calib_flip,kps,method=cv.RANSAC)
    print(outliers)

    warp_mask = cv.cvtColor(np.zeros(dims,dtype=np.float32),cv.COLOR_GRAY2BGR)
    print("mask shape",np.shape(warp_mask))
    warp_mask[calibs_int[:,0],calibs_int[:,1]] = bgr_dict["magenta"]

    warp_mask = cv.warpPerspective(warp_mask,trans_mat,(dims[1],dims[0]),warp_mask)
    warp_mask[kps_int[:,1],kps_int[:,0]] = bgr_dict["green"]
    cv.imshow("transfor, green=real",warp_mask)

    # have not calibrated camera, going to create an estimate calibration matrix
    f_x = 320
    f_y = 240
    c_x = 160
    c_y = 120
    K = np.array([
        [f_x,   0, c_x],
        [  0, f_y, c_y],
        [  0,   0,   1]
    ],dtype=np.float32)

    num_solutions,rotation,translation,normal = cv.decomposeHomographyMat(trans_mat,K)
    print(num_solutions,np.shape(rotation),np.shape(translation),np.shape(normal))
    for i in range(num_solutions):
        print(f"solution {i}")
        rot_vec,_ = cv.Rodrigues(rotation[i])
        angle_radians = np.linalg.norm(rot_vec)
        axis = rot_vec.ravel() / angle_radians
        print(f"Rotation axis: X={np.degrees(axis[0]):.3f}, Y={np.degrees(axis[1]):.3f}, Z={np.degrees(axis[2]):.3f}")

        print(f"\t|rotation\t|translation\t|normal")
        for j in range(3):
            axis = ["x","y","z"]
            print(f"      {axis[j]}\t|{rot_vec[j]}\t|{translation[i][j]}\t|{normal[i][j]}")

    end_time = time.perf_counter()

    ################################################
    # end of script with a bunch of graphics stuff
    ################################################

    fig, axs = plt.subplots(2,2,figsize=(12,9))
    ax1,ax2 = axs[0]
    ax3,ax4 = axs[1]

    mask = np.zeros(dims,dtype=np.uint8)
    mask = draw_kps(mask,kp)
    for i in range(len(kp_arr)):
        x = int(kp_arr[i][1])
        y = int(kp_arr[i][0])
        mask[x][y] = 255

    kps_idx_arith = [
        x 
        for xs in kp_groups_idx[0]
        for x in xs
        ]
    kps_idx_geom = [
        x 
        for xs in kp_groups_idx[1]
        for x in xs
        ]
    
    kp_mask = []
    for mean_method, kp_idx_set in enumerate(kp_groups_idx):
        mask_temp = np.zeros(dims,dtype=np.uint8)
        for line,kps in enumerate(kp_idx_set):
            mask_temp = draw_kps(mask_temp,kp,kps,bgr_dict[list(bgr_dict.keys())[line]])
        kp_mask.append(mask_temp)

    mask_arith = np.array(mask)
    mask_geom = np.array(mask)
    for key,value in centroid_dict.items():
        b = value[0]/np.sin(value[1])
        m = -np.cos(value[1])/np.sin(value[1])
        poly = Polynomial([b,m],domain=[0,dims[1]],window=[0,dims[1]])
        if "mean_arith" in key:
            ax4.scatter(value[1],value[0],marker="x")
            x_vals, y_vals = poly.linspace(n=50)
            ax3.plot(x_vals,y_vals)
            cv.line(mask_arith,(0,int(poly(0))),(dims[1],int(poly(dims[1]))),(0,255,0),1)
        elif "mean_geom" in key:
            ax4.scatter(value[1],value[0],s=6)
            x_vals, y_vals = poly.linspace(n=50)
            ax3.plot(x_vals,y_vals,linestyle="dashed")
            cv.line(mask_geom,(0,int(poly(0))),(dims[1],int(poly(dims[1]))),(0,255,0),1)
        #print(key,value)
    
    cv.imshow("mask",mask)
    cv.waitKey(1)    
    cv.imshow("arith",mask_arith)
    cv.waitKey(1)    
    cv.imshow("geom",mask_geom)
    cv.waitKey(1)    
    for i in range(len(kp_mask)):
        cv.imshow(f"kp_mask{i}",kp_mask[i])
        cv.waitKey(1)    

    for i in range(len(poly_hough_lines)):
        x_vals, y_vals = poly_hough_lines[i].linspace(n=50)
        ax1.plot(x_vals,y_vals)
    ax1.set_xlim(left=0,right=320)
    ax1.set_ylim(bottom=0,top=240)

    ax2.grid(True)
    ax2.set_xlabel("theta (angle)")
    ax2.set_ylabel("rho (dist)")
    #ax2.xaxis.set_major_formatter(tck.FormatStrFormatter('%g $\pi$')) #this was not it
    #ax2.xaxis.set_major_locator(tck.MultipleLocator(np.pi / 2)) 
    ax2.autoscale(axis="x",tight=True)
    ax2.scatter(lin_pol[:,2],lin_pol[:,1],c=clusters["labels"],s=8,marker="x")#theta,rho

    ax3.set_xlim(ax1.get_xlim())
    ax3.set_ylim(ax1.get_ylim())
        
    ax4.grid(True)
    ax4.set_xlim(ax2.get_xlim())
    ax4.set_ylim(ax2.get_ylim())

    #this is for personal use, change "+X+Y" to change where plot window opens
    mngr = plt.get_current_fig_manager()
    mngr.window.geometry("-100-100")
    
    plt.gcf().canvas.mpl_connect('key_press_event', close_figure)
    plt.show()

    return end_time-start_time if start_time !=0 else 0

if __name__ == '__main__':
    
    imagefile = cv.imread(img_str, cv.IMREAD_GRAYSCALE)
    #img_bgr = cv.cvtColor(imagefile,cv.COLOR_GRAY2BGR)
    assert imagefile is not None, "file could not be read, check with os.path.exists()"
    start_time = time.perf_counter()
    # img_proc returns class with keypoints, conts, lines_polar, lines_pts, img_dims
    ret = imp.img_proc(imagefile,showimg=True)
    #print(ret.img_dims,type(ret.img_dims))

    progtime = pos_calc(ret.keypoints,ret.conts,ret.lines_polar,ret.lines_pts,ret.img_dims,start_time)

    print(f"\nposition_calc.py took: {progtime*10**3:.4f} ms")
    cv.waitKey(0)
    cv.destroyAllWindows()
