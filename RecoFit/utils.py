import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

def load_data(participants = 'all', exercises = 'all'):
    # Extract recordings
    dataset = sio.loadmat(
        "RecoFit\\exercise_data.50.0000_singleonly.mat",
        struct_as_record=False,
        squeeze_me=True
    )['subject_data']
    selected_recordings = []

    if participants == 'all':
        pass
    else:
        raise ValueError(f'Unrecognized participants parameter: {participants}')

    if exercises == 'all':
        pass
    elif exercises == 'top 10':
        selected_exercises = {
            "Two-arm Dumbbell Curl (both arms, not alternating)",
            "Dip",
            "Shoulder Press (dumbbell)",
            "V-up",
            "Burpee",
            "Pushup (knee or foot variation)",
            "Squat (arms in front of body, parallel to ground)",
            "Lunge (alternating both legs, weight optional)",
            "Sit-up (hands positioned behind head)",
            "Overhead Triceps Extension"
        }
    elif isinstance(exercises, str):
        selected_exercises = [exercises]
    elif isinstance(exercises, list):
        selected_exercises = set(exercises)
    elif isinstance(exercises, set):
        selected_exercises = exercises
    else:
        raise ValueError(f'Unrecognized exercises: {exercises}')

    for i in range(dataset.shape[0]):
        for j in range(dataset.shape[1]):
            cell = dataset[i, j]

            # Normalize cell contents
            if hasattr(cell, "activityReps"):
                recordings = [cell]
            elif isinstance(cell, np.ndarray):
                recordings = cell.flat
            else:
                continue

            for k, recording in enumerate(recordings):

                if not hasattr(recording, "activityReps"):
                    continue

                if exercises != 'all' and recording.activityName not in selected_exercises:
                    continue

                if recording.activityReps <= 0:
                    continue

                selected_recordings.append({
                    "subject_id": recording.subjectID,
                    "subject_index": i,
                    "exercise": recording.activityName,
                    "repetitions": recording.activityReps,
                    "recording_index": k,
                    "data": recording.data,
                    "sample_rate": recording.sampleRate
                })

    return selected_recordings

def extract_signals(recording):
    """Extract timestamps and six primary sensor axes from a recording."""

    accel = np.asarray(recording["data"].accelDataMatrix)
    gyro = np.asarray(recording["data"].gyroDataMatrix)

    if not np.array_equal(accel[:, 0], gyro[:, 0]):
        raise ValueError("Accelerometer and gyroscope timestamps do not match.")

    timestamps = accel[:, 0]
    signals = np.column_stack((accel[:, 1:], gyro[:, 1:]))

    return timestamps, signals

def process_recordings(recordings):
    ret = []
    for rec in recordings:
        timestamps, signals = extract_signals(rec)

        ret.append({
            "subject_id": rec["subject_id"],
            "exercise": rec["exercise"],
            "repetitions": rec["repetitions"],
            "timestamps": timestamps,
            "signals": signals
        })
    return ret

def inspect_recording(recording):
    """Print metadata and sensor matrix information for one recording."""

    print(f"Exercise: {recording['exercise']}")
    print(f"Subject: {recording['subject_id']}")
    print(f"Repetitions: {recording['repetitions']}")
    print(f"Sample rate: {recording['sample_rate']} Hz")

    for name in ["accelDataMatrix", "gyroDataMatrix",
                 "slaveAccelDataMatrix", "slaveGyroDataMatrix"]:

        matrix = np.asarray(getattr(recording["data"], name))

        print(f"\n{name}")
        print(f"Shape: {matrix.shape}")
        print(f"Dtype: {matrix.dtype}")

        if matrix.size:
            print("First 5 rows:")
            print(matrix[:5])

            if matrix.ndim == 2 and matrix.shape[1] > 0:
                timestamps = matrix[:, 0]
                differences = np.diff(timestamps)

                print(f"First column range: {timestamps.min()} to {timestamps.max()}")

                if len(differences):
                    print(f"Median first-column difference: {np.median(differences)}")
                    print(f"Monotonically increasing: {np.all(differences > 0)}")


def plot_recording(recording):
    """Plot the primary accelerometer and gyroscope signals."""

    accel = np.asarray(recording["data"].accelDataMatrix)
    gyro = np.asarray(recording["data"].gyroDataMatrix)

    if (accel.ndim != 2 or gyro.ndim != 2
            or accel.shape[1] < 4 or gyro.shape[1] < 4):
        raise ValueError("Expected sensor matrices with timestamp and 3 axes.")

    fs = recording["sample_rate"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Generate time axes from sample indices
    accel_time = np.arange(len(accel)) / fs
    gyro_time = np.arange(len(gyro)) / fs

    axis_names = ["X", "Y", "Z"]

    for i, axis_name in enumerate(axis_names):
        axes[0].plot(accel_time, accel[:, i + 1], label=axis_name)
        axes[1].plot(gyro_time, gyro[:, i + 1], label=axis_name)

    axes[0].set_title("Accelerometer")
    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()

    axes[1].set_title("Gyroscope")
    axes[1].set_ylabel("Angular velocity (degrees/s)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].legend()

    fig.suptitle(
        f"{recording['exercise']} - "
        f"{recording['repetitions']} repetitions"
    )

    plt.tight_layout()
    plt.show()

