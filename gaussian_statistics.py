# -*- coding: utf-8 -*-
"""
Created on Wed Apr  9 13:56:53 2025

@author: Alexandros Papagianakis, Christine Jacobs-Wagner lab
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')
import random
import pandas as pd



def msd_calculation(particle_id, compatible_df, particle_id_column, max_time_lag, scale=0.066, interval=50):
    """
    This function is used to estimate the Δx / Δy displacements and the MSD of the tracked particles.
    The particle displacements are estimated by shifting the pandas dataframe x and y columns by a number of frames.
    All the possible displacements and time-delays are marked.

    This fucntion requires a particle specific datagrame from the 'tracked_particles_df' or the 'tracked_particles_in_cells_df' padnas dataframes returned by the 'tracking_the_particles' or the 'cell_based_tracking' function.
    This dataframe includes all the trajectories inside or outside cell meshes.

    Parameters
    ----------
    compatible_df: pandas DataFrame - a dataframe including the linked particle positions
        It should include the following entries:
            'frame': the frames of the particle position (time-points)
            'x': the x-coordinate of the particle center per frame
            'y': the y-coordinate of the particle center per frame
            'particle_trajectory_id': stirng - the ID of the particle trajectory
    particle_id: string - the particle trajectory id as described in the "particle_id_column"
    particle_id_column: string - the label of the column that includes the particle ID in the pandas dataframe
    max_time_lag: integer - the maximum time lag to calculate the MSD, starting from a time lag of 1 to the max

    Returns
    -------
    msd_df: pandas dataframe
        columns: 'lag_time_sec' - the lag time in sec
                 'msd' - the msd in μm^2
                 'N' - the number of displacements for the corresponding time lag
                 'particle' - string, the ID of the particle trajectory
    """

    # create a dataframe to save the Δx and Δy values for each lag time (τ)
#        displacement_df = pd.DataFrame(columns=['dx_micron', 'dy_micron', 'lag_time_sec', 'displacement_sqr', 'particle', 'cell', 'particle_fluor'])
    
    compatible_df['particle_trajectory_id'] = compatible_df[particle_id_column]
    msd_df = pd.DataFrame(columns=['lag_time_sec', 'msd', 'N', 'particle_trajectory_id'])
    
    particle_df = compatible_df[compatible_df['particle_trajectory_id']==particle_id]
    n_frames = int(particle_df.frame.max()+1)

    if particle_df['frame'].duplicated().any() == True:
        print('partilce', particle_id, 'contains duplicated positions. This particle will not be included in the analysis...')
    elif particle_df['frame'].duplicated().any() == False:
        
        print('estimating the MSD of ',particle_id,', with a total number of frames:', particle_df.shape[0])
        
        new_index = pd.Index(np.arange(0,n_frames), name='index_frame')
        particle_df = particle_df.set_index('frame').reindex(new_index) # reindex the particle dataframe filling the missing frames with null
        particle_df['frame'] = particle_df.index

        # get the x,y,τ dimensions of the particle
        x = particle_df['x']
        y = particle_df['y']
        f = particle_df['frame']
        p = particle_id

        # iterating over the lagtimes
        for lag_t in range(1,max_time_lag+1):
#                print('lagtime:', self.interval*lag_t, 'msec')
#            for lag_t in range(1,track.n_frames):
#                print('lagtime:', track.interval*lag_t, 'msec')
            # get the x,y,τ dimensions of the shifted dataframe column. The shift is the τ
            shift_x = particle_df['x'].shift(lag_t)
            shift_y = particle_df['y'].shift(lag_t)
            shift_f = particle_df['frame'].shift(lag_t)
            particle_displacement_df = pd.DataFrame()
            particle_displacement_df['dx_micron'] = (x-shift_x)*scale
            particle_displacement_df['dy_micron'] = (y-shift_y)*scale
#                particle_displacement_df['lag_time_msec'] = (f-shift_f)*track.interval
            particle_displacement_df['lag_time_sec'] = (f-shift_f)*interval/1000
            particle_displacement_df['displacement_sqr'] = particle_displacement_df['dx_micron']**2 + particle_displacement_df['dy_micron']**2
#             particle_displacement_df['particle_trajectory_id'] = p
            particle_displacement_df = particle_displacement_df[particle_displacement_df['lag_time_sec']==(lag_t*interval/1000)]
            particle_displacement_df = particle_displacement_df[~particle_displacement_df['dx_micron'].isnull()]
            frames_n = particle_displacement_df.shape[0]
            msd_dictionary = {}
            if frames_n > 0:
                msd_dictionary['lag_time_sec'] = lag_t*interval/1000
                msd_dictionary['msd'] = particle_displacement_df['displacement_sqr'].mean()
                msd_dictionary['N'] = frames_n
                msd_dictionary['particle_trajectory_id'] = p
                # msd_df = msd_df.append(msd_dictionary, ignore_index=True)
                msd_df = pd.concat([msd_df, pd.DataFrame([msd_dictionary])], ignore_index=True)
#        return displacement_df, msd_df
    return msd_df



def apply_msd_estimation(particle_df, particle_id_column, max_tau, scale, interval):
    i = 0
    for particle_id in particle_df[particle_id_column].unique():
        pre_msd = msd_calculation(particle_id, particle_df, particle_id_column, max_tau, scale, interval)
        if i == 0:
            final_df = pre_msd
            i+=1
        else:
            final_df = pd.concat([final_df, pre_msd])

    return final_df



def get_alpha2_dictionary(long_track_df, scale_, frame_lag_):
    """
    This function uses the alpha2_estimation function to return a dictionary
    which includes the particle IDs as keys linked to the non-gaussian parameter values.
    
    The track_df (x,y,t positions of trakced particles) and the MSD dataframe of the long trajectories (>=200frames)
    are the inputs.
    """
    
    def alpha2_estimation(dataframe_curated, scale=scale_, frame_lag=frame_lag_):
        """
        non-Gaussian parameter estimation
        https://journals.aps.org/pre/pdf/10.1103/PhysRevE.100.033211
        """
        dataframe_curated = dataframe_curated.sort_values(['particle_complex', 'frame'])
        dataframe_curated['particle'] = dataframe_curated.particle_complex.astype('category').cat.codes

        x_use = 'x'
        y_use = 'y'
            
        dx = (dataframe_curated[x_use].shift(-frame_lag) - dataframe_curated[x_use])*scale
        dy = (dataframe_curated[y_use].shift(-frame_lag) - dataframe_curated[y_use])*scale
        df = dataframe_curated['frame'].shift(-frame_lag) - dataframe_curated['frame']
        dparticle = dataframe_curated['particle'].shift(-frame_lag) - dataframe_curated['particle']
    
        dataframe_curated['dx'] = dx
        dataframe_curated['dy'] = dy
        dataframe_curated['df'] = df
        dataframe_curated['dparticle'] = dparticle
        
        dataframe_curated = dataframe_curated[(dataframe_curated['df']==frame_lag) & (dataframe_curated['dparticle']==0)]
        displacements_sqr = (dataframe_curated['dx']**2 + dataframe_curated['dy']**2).values
        displacements = np.sqrt(displacements_sqr)
        al2 = np.mean(displacements**4)/(2*(np.mean(displacements**2)**2))-1
        mean_disp = np.mean(displacements)
        max_disp = np.max(displacements)
        min_disp = np.min(displacements)
        std_disp = np.std(displacements)
        
        return al2, mean_disp, max_disp, min_disp, std_disp
    
    alpha2_df = long_track_df.groupby(['particle_complex']).apply(alpha2_estimation)
    alpha2_dict = alpha2_df.to_dict()
    
    return alpha2_dict



def diffusion_coefficient_calculation(msd, time_lag, dimensionality, alpha):
    return msd/(2*dimensionality*time_lag**alpha)


def stokes_einstein(radius, viscosity):
    """
    Parameters
    ----------
    radius : float
        the spherical particle radius in μm.
    viscosity : float
        the viscosity of a monodisperse homoegeneous medium in Pa sec.

    Returns
    -------
    the diffusion coefficient of the tracer in μm^2/sec.

    """
    kb = 1.38064852 * (10**-23) * (10**18) # Pa μm^3 K-^1
    # t = 303.15 # K (or 30 C)
    t = 293.15 # K (or 22 C)
    
    return (kb * t) / (radius * viscosity * 6 * np.pi)


def alpha_dictionary_estimation(particle_msd_df, window_, static_corrected_=False):
    
    def alpha_estimation(particle_msd_df, window=window_, static_corrected=static_corrected_):
        """
        This function estimates the alpha for an MSD/lag-time window specified as a global variable
        """
        if static_corrected:
            return np.polyfit(np.log10(particle_msd_df.lag_time_sec[window[0]:window[1]]), 
                              np.log10(particle_msd_df.msd_cor[window[0]:window[1]]), 1)[0]
        else:
            return np.polyfit(np.log10(particle_msd_df.lag_time_sec[window[0]:window[1]]), 
                              np.log10(particle_msd_df.msd[window[0]:window[1]]), 1)[0]
            
    alpha_df = particle_msd_df.groupby(['particle_complex']).apply(alpha_estimation)
    alpha_dict = alpha_df.to_dict()
    
    return alpha_dict


# def get_rolling_window_alpha(dataframe, window=5, max_length=100, interval=0.05):
#     mean_df = dataframe[['lag_time_sec','msd']].groupby('lag_time_sec').median()
#     lag_t = mean_df.index.tolist()
#     msd = mean_df.msd.tolist()
    
#     slope_list = []
#     time_list = []
    
#     for i in range(max_length-window):
#         data_t = np.log10(lag_t[i:i+window])
#         data_msd = np.log10(msd[i:i+window])
#         slope_list.append(np.polyfit(data_t, data_msd, 1)[0])
#         time_list.append(i*interval+interval)
    
#     return slope_list, time_list


# def get_extending_window_alpha(dataframe, max_length=100, interval=0.05):
#     mean_df = dataframe[['lag_time_sec','msd']].groupby('lag_time_sec').median()
#     lag_t = mean_df.index.tolist()
#     msd = mean_df.msd.tolist()
    
#     slope_list = []
#     time_list = []
    
#     for i in range(1, max_length-1):
#         data_t = np.log10(lag_t[0:i+1])
#         data_msd = np.log10(msd[0:i+1])
#         slope_list.append(np.polyfit(data_t, data_msd, 1)[0])
#         time_list.append(i*interval)
    
#     return slope_list, time_list



def bootstrap_gaussian_stats(gaussian_df, statistic, sample_size, iterations, random_seed):
    
    sample_dict = {}
    
    stat_list = gaussian_df[statistic].to_list()
    random.seed(random_seed)
    for i in range(iterations):
        sample_dict[i] = random.choices(stat_list, k=sample_size)
    
    return sample_dict



def get_alpha_ratio(sample_list, alpha_threshold):
    
    return np.nonzero(np.array(sample_list)>=alpha_threshold)[0].shape[0]/np.array(sample_list).shape[0]



def collect_alpha_ratios(boots_dict, alpha_threshold):
    
    alpha_ratios = []
    
    for i in boots_dict:
        sample_list = boots_dict[i]
        alpha_ratios.append(get_alpha_ratio(sample_list, alpha_threshold))
        
    return alpha_ratios



def analyze_percentage_of_moving_particles(gaussian_df, random_seed, alpha_threshold):  
    boots_dict = bootstrap_gaussian_stats(gaussian_df, 'alpha', 50, 1000, random_seed)
    return collect_alpha_ratios(boots_dict, alpha_threshold)
        


def boostrapped_analysis(gaus_df, sample_size, iterations, initial_seed, alpha_threshold):
    
    good_gaus_df = gaus_df[gaus_df.mixed_gaussian_class_verb =='included']
    
    boots_list = []
    time_list = []
    
    r = initial_seed
    for expi in range(int(gaus_df.time_sample.max())+1):
        exp_gaus_df = good_gaus_df[good_gaus_df.time_sample==expi]
        time_list.append(exp_gaus_df.relative_time.unique().mean())
        boots_list.append(bootstrap_gaussian_stats(exp_gaus_df, 'alpha', sample_size, iterations, r))
        r+=1
    
    ratios_list = []
    for bt in boots_list:
        ratios_list.append(collect_alpha_ratios(bt, alpha_threshold))
        
    return boots_list, ratios_list, time_list



def get_average_ratio_and_error(ratios_list):
    
    mean_ratio = []
    std_ratio = []
    for rat in ratios_list:
        mean_ratio.append(np.mean(np.array(rat)*100))
        std_ratio.append(np.std(np.array(rat)*100))
    
    return mean_ratio, std_ratio



def get_msd_intercept_dataframe(msd_df, track_df, tau_max):
    
    if 'particle_complex' not in msd_df.columns:
        msd_df['particle_complex'] = msd_df.particle
    if 'particle_complex' not in track_df.columns:
        track_df['particle_complex'] = track_df.particle_trajectory_id
    
    msd_df_inter = msd_df[msd_df.lag_time_sec==msd_df.lag_time_sec.min()]
    
    if 'relative _length' in track_df.columns:
        rel_cell_pos_dict = track_df.groupby('particle_trajectory_id').relative_length.median().to_dict()
        abs_cell_pos_dict = track_df.groupby('particle_trajectory_id').centered_arch_length.median().to_dict()
        msd_df_inter['relative_position'] = msd_df_inter.particle_complex.map(rel_cell_pos_dict)
        msd_df_inter['absolute_position'] = msd_df_inter.particle_complex.map(abs_cell_pos_dict)
    
    if 'gaussian_volume' in track_df.columns:
        gaussian_vol_dict = track_df.groupby('particle_trajectory_id').gaussian_volume.median().to_dict()
        gaussian_stats = True
    elif 'gaussian_vol' in track_df.columns:
        gaussian_vol_dict = track_df.groupby('particle_trajectory_id').gaussian_vol.median().to_dict()
        gaussian_stats = True
    else:
        gaussian_stats = False
    
    if gaussian_stats:
        msd_df_inter['gaussian_volume'] = msd_df_inter.particle_complex.map(gaussian_vol_dict)
        msd_df_inter['radius_proxy'] = msd_df_inter.gaussian_volume**(1/3)

    alpha_dict = alpha_dictionary_estimation(msd_df, (0,tau_max))
    msd_df_inter['alpha'] = msd_df_inter.particle_complex.map(alpha_dict)
    msd_df_inter['Deff'] = msd_df_inter.apply(lambda x: diffusion_coefficient_calculation(x.msd, x.lag_time_sec, 2, x.alpha), axis=1)

    return msd_df_inter
        