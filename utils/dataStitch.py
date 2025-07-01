import pandas as pd
import numpy as np
import spatialmath as sm

def stitch_data(marker_data: pd.core.frame.DataFrame, optitrack_data: pd.core.frame.DataFrame) -> pd.core.frame.DataFrame:
    """
    This function stitches together marker data and optitrack data into a single DataFrame.
    
    Parameters:
    marker_data (pd.DataFrame): DataFrame containing marker data.
    optitrack_data (pd.DataFrame): DataFrame containing optitrack data.
    
    Returns:
    pd.DataFrame: A DataFrame containing the stitched data.
    """
    # --------------------------------- TRIM TIME -------------------------------- #
    marker_max_time = marker_data['timestamp'].max()
    optitrack_max_time = optitrack_data['time'].max()

    # Find the lowest max timestamp
    lowest_max_time = min(marker_max_time, optitrack_max_time)

    # Trim both datasets
    marker_data = marker_data[marker_data['timestamp'] < lowest_max_time]
    optitrack_data = optitrack_data[optitrack_data['time'] < lowest_max_time]

    # ------------------------------ TRIM TIME SCALE ----------------------------- #
    if len(optitrack_data) < len(marker_data):
        print("Optitrack data is shorter than marker data, syncing will be based on Optitrack timestamps.")
        marker_data_synced = []
        for i in range(len(optitrack_data)):
            time = optitrack_data.iloc[i, 0]
            if time > marker_data.iloc[-1, 0]:
                break
            closest_idx = (marker_data['timestamp'] - time).abs().idxmin()
            tmp = marker_data.iloc[closest_idx].copy()
            tmp.name = i
            marker_data_synced.append(tmp)
        marker_data = pd.DataFrame(marker_data_synced)
    else:
        print("Marker data is shorter than or equal to Optitrack data, syncing will be based on Marker timestamps.")
        optitrack_data_synced = []
        for i in range(len(marker_data)):
            time = marker_data.iloc[i, 0]
            if time > optitrack_data.iloc[-1, 0]:
                break
            closest_idx = (marker_data['timestamp'] - time).abs().idxmin()
            tmp = optitrack_data.iloc[closest_idx].copy()
            tmp.name = i
            optitrack_data_synced.append(tmp)
        optitrack_data = pd.DataFrame(optitrack_data_synced)

    # ----------------------- APPLY TRANSFORM TO WIRE DATA ----------------------- #
    #Reorrient the marker data to match the Optitrack data
    offset = 1
    cam_pos = sm.SE3(optitrack_data.iloc[0].values[7*2 + offset:7*2+3 + offset].astype(float))
    cam_rot = sm.SE3.RPY([np.pi, 0, np.pi])
    cam_T = cam_pos * cam_rot
    # print(cam_T)

    # Apply the transformation to the marker data
    marker_data_transformed = marker_data.copy()
    offset = 4
    for i in range(len(marker_data_transformed)):
        for j in range(len(marker_data_transformed.columns) //17):
            pos =  sm.SE3(marker_data_transformed.iloc[i, offset + 17*j + 3 : offset + 17*j+6].values.astype(float))
            quat = marker_data_transformed.iloc[i, offset + 17*j + 6 : offset + 17*j+10].values.astype(float) # x,y,z,w
            quat = sm.UnitQuaternion(s = quat[3], v = quat[:3]).SE3()
            pos = cam_T * pos * quat
            marker_data_transformed.iloc[i, offset + 17*j + 3 : offset + 17*j+6] = pos.t
            q = sm.base.r2q(pos.R)
            marker_data_transformed.iloc[i, offset + 17*j + 6 : offset + 17*j+10] = [q[1], q[2], q[3], q[0]]
    
    marker_data = marker_data_transformed

    merged_data = pd.merge(optitrack_data, marker_data_transformed, left_index=True, right_index=True, how='inner')
    return merged_data

    


if __name__ == '__main__':
    # Read the CSV file
    file_path = 'data/trackdlo/marker_data_20250609_160536-part-1.csv'
    marker_data = pd.read_csv(file_path)
    file_path = 'data/trackdlo/2025_06_09_18_06_59.csv'
    optitrack_data = pd.read_csv(file_path)
    merged_data = stitch_data(marker_data, optitrack_data)
    merged_data.to_csv('data/trackdlo/merged_data.csv', index=False)

