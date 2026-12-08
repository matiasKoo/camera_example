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
db_min_samp = 15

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

def draw_kps(mask,kp,kp_idx=None,c_bgr=(0,0,255),flag=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS):
    # draw only some indices
    # for some reason I pass indices as a separate variable instead of just slicing the kp arr itself
    if kp_idx is not None:
        try:
            len(kp_idx) # ints raise TypeError
            kp_sel = []
            #print(f"draw_kp() got indices:{type(kp_idx),kp_idx}")
            for i in range(len(kp_idx)):
                kp_sel.append(kp[kp_idx[i]])
        except TypeError:
            kp_sel = [kp[kp_idx]]
        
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


def kp_classify(jenks,kp_arr,mean_lines,dims): # assumes shape (2,2*n,2)
    ret = []
    for i in range(len(mean_lines)):
        lines = []
        for j in range(len(mean_lines[i])):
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
            # d_sq = d**2 = (mx0-y0+b)**2 / (m**2 + 1)
            d_sq = (coefs[1]*kp_arr[:,0] - kp_arr[:,1] + coefs[0])**2 / (coefs[1]**2 + 1)
            # logic to classify close points in kp_arr
            # k means, log to reduce outlier impact
            log_d = np.log1p(d_sq)
            #log_d_idx = np.stack((range(len(log_d)),log_d),axis=1) # need to keep original idx
            sorted_idx = np.argsort(log_d)
            #fit_start = time.perf_counter()
            jenks.fit(log_d[sorted_idx])
            #fit_end = time.perf_counter()
            #print(f"~~~~~~~~~~~~~~~~~~~~~~~~~~~\nloop {1+i+j}:\njnb fit took: {(fit_end-fit_start)*10**3:.4f}ms\n~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            #get lower group
            min_label = np.min(jenks.labels_)
            min_group_idx = np.asarray(jenks.labels_ == min_label).nonzero()[0]
            ret.append(sorted_idx[min_group_idx])

        # calculate intersection of mean lines and classify a kp as center
        # maybe not needed?
        """
        for j in range(len(lines)-1):
            diff = lines[j]-lines[j+1]
            # solving for x0 in g(x0)=0 gives us intersection (x0,y0) at f1(x0)=y0 
            x_crossing = diff.roots()[0]
            y_crossing = lines[0](x_crossing)
            # calculate closest keypoint from each intersection
            dists = np.sum((kp_arr-(x_crossing,y_crossing))** 2, axis=1) #squared dist
            idx = np.argmin(dists)
        """
    return ret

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
    print("Projected:\t--------------------")
    print(f"PX:median: {np.median(dists_proj):.2f}px, mean: {np.mean(dists_proj):.2f}px")

    return 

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

    #loop_monster_start = time.perf_counter()
    jenks = jnb(2)
    kp_group_idx = kp_classify(jenks,kp_arr,mean_lines,dims)
    print(f"group idx:\n{kp_group_idx}")

    if len(kp_group_idx) > 4:
        print("selecting most likely lines, more than 2*2 classified")
        # keep only 2*2 longest point groups (need to fix this when picking if mean/arith)
        # this turned out way too long, probably not doing this the smart way
        group_half = int(len(kp_group_idx)/2)
        if group_half != len(kp_group_idx)/2:
            warnings.warn("kp_group_idx not even")
            print(f"group_half: {group_half}, len(kp_group_idx)/2: {len(kp_group_idx)/2}")

        pts_len_arr = []
        for x in kp_group_idx:
            pts_len_arr.append(len(x))
        pts_len_arr = np.reshape(np.asarray(pts_len_arr),(2,group_half))
        pts_len_arr = np.sort(pts_len_arr,axis=1)
        g0_longest = [pts_len_arr[0,-1],pts_len_arr[0,-2]]
        g1_longest = [pts_len_arr[1,-1],pts_len_arr[1,-2]]
        print(g0_longest,g1_longest)
        shortened_kp_groups = []
        for i,x in enumerate(kp_group_idx):
            if i < group_half and (len(x) >= g0_longest[0] or len(x) >= g0_longest[1]):
                shortened_kp_groups.append(x)
            if i >=group_half and (len(x) >= g1_longest[0] or len(x) >= g1_longest[1]):
                shortened_kp_groups.append(x)
        kp_group_idx = shortened_kp_groups
                
    #print(f"kp_classify took:{(time.perf_counter()-loop_monster_start)*10**3:.4f}ms")
    
    
    #fig, axs_0 = plt.subplots(2,2,squeeze=True)
    center_pt_ari = np.intersect1d(kp_group_idx[0],kp_group_idx[1])
    center_pt_geom = np.intersect1d(kp_group_idx[2],kp_group_idx[3])
    print(center_pt_ari,center_pt_geom)
    #if img is not None:
    #   imgs = []
    #   for i in range(len(kp_group_idx)):
    #       imgs.append(img)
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
        # cos a = total_len/expected_len (when middle point is exaclty 230 away...)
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

    kp_mask = []
    for i in range(len(kp_group_idx)):
        kp_mask.append(draw_kps(np.zeros(dims,dtype=np.uint8),kp,kp_group_idx[i],bgr_dict[list(bgr_dict.keys())[i]]))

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
    # okay baseline pic initial test pic, distances were not controlled very well in these
    #imagefile = cv.imread('img/data/13_50_19_11_26-im_bw.png', cv.IMREAD_GRAYSCALE)
    # intial test pic with about 15 deg tilt around vertical axis
    #imagefile = cv.imread('img/data/13_55_19_11_26-im_bw.png', cv.IMREAD_GRAYSCALE)
    # intial test pic with about 45 deg tilt around vertical axis
    #imagefile = cv.imread('img/data/14_00_19_11_26-im_bw.png', cv.IMREAD_GRAYSCALE)
    # second measurements, good baseline near perpendicular/centered pic
    #imagefile = cv.imread("img/data/26-12-08_13-42-im_bw.png", cv.IMREAD_GRAYSCALE)
    # secon measurements, camera at center height, moved right at 230cm radius a distance equal to ~15,7deg
    imagefile = cv.imread("img/data/26-12-08_13-54-im_bw.png", cv.IMREAD_GRAYSCALE)

    #img_rgb = cv.cvtColor(imagefile,cv.COLOR_GRAY2RGB)
    assert imagefile is not None, "file could not be read, check with os.path.exists()"

    start_time = time.perf_counter()
    # img_proc returns class with keypoints, conts, lines_polar, lines_pts, img_dims
    ret = imp.img_proc(imagefile,showimg=True)
    #print(ret.img_dims,type(ret.img_dims))

    progtime = pos_calc(ret.keypoints,ret.conts,ret.lines_polar,ret.lines_pts,ret.img_dims,start_time)

    print(f"\nposition_calc.py took: {progtime*10**3:.4f} ms")
    cv.waitKey(0)
    cv.destroyAllWindows()
