import SimpleITK as sitk
import os
import os
import pydicom
from collections import defaultdict
import shutil
import numpy as np
import dicom2nifti


def separate_dicom_series(input_folder, output_base_folder, reg_suffix="REG"):
    """
    Separate DICOM files into subfolders based on their Series Instance UID and associate REG files.

    Args:
        input_folder (str): Path to the folder with combined DICOM files.
        output_base_folder (str): Path to the folder where series will be separated.
        reg_suffix (str): Unique identifier for registration files in their names (default: "REG").
    """
    # Dictionary to hold files grouped by Series Instance UID
    series_files = defaultdict(list)
    reg_files = []

    # Iterate through all files in the input folder
    for filename in os.listdir(input_folder):
        file_path = os.path.join(input_folder, filename)
        if os.path.isfile(file_path):
            try:
                # Check if the file is a registration file
                if reg_suffix in filename:
                    reg_files.append(file_path)  # Add to REG files list
                else:
                    # Read the DICOM file metadata
                    dicom_data = pydicom.dcmread(file_path, stop_before_pixels=True)
                    # Get the Series Instance UID
                    series_uid = dicom_data.SeriesInstanceUID
                    # Add the file to the corresponding series
                    series_files[series_uid].append(file_path)
            except Exception as e:
                print(f"Skipping non-DICOM file: {filename}, Error: {e}")

    # Create subfolders for each series and move the files
    series_to_reg_map = {}
    for series_uid, files in series_files.items():
        # Create a folder for the series
        series_folder = os.path.join(output_base_folder, series_uid)
        os.makedirs(series_folder, exist_ok=True)

        # Move the DICOM files to the series folder
        for file_path in files:
            shutil.copy(file_path, series_folder)

        # Attempt to associate a REG file (heuristic-based)
        if reg_files:
            # Simple heuristic: Associate the next available REG file (can refine this)
            reg_file = reg_files.pop(0)
            shutil.copy(reg_file, series_folder)
            series_to_reg_map[series_uid] = reg_file
            print(f"Associated REG file: {reg_file} with Series: {series_uid}")

    print("DICOM series separation and registration file association completed.")
    return series_to_reg_map

def read_dicom_series(dicom_folder):
    """Read a DICOM series from a folder and return the volume."""
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_folder)
    # delete the last element of the list if it is a REG file
    if "REG" in dicom_names[-1]:
        dicom_names.pop(-1)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    return image

def apply_registration(fixed_image, moving_image, transform):
    """Apply a transformation to align moving_image to fixed_image."""

    # Apply the transform
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_image)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetTransform(transform)
    resampled_image = resampler.Execute(moving_image)
    return resampled_image

def merge_volumes(volumes):
    """Merge a list of volumes into a single volume."""
    # Start with the first volume
    merged_volume = volumes[0]
    for volume in volumes[1:]:
        merged_volume = sitk.Maximum(merged_volume, volume)  # Combine by taking max intensity
    return merged_volume

def save_combined_volume(image, output_path):
    """Save the combined volume as a NIFTI file."""
    sitk.WriteImage(image, output_path)

def find_registration_files(input_folder, reg_suffix="REG"):
    """
    Find registration files in a folder based on their names.

    Args:
        input_folder (str): Path to the folder with registration files.
        reg_suffix (str): Unique identifier for registration files in their names (default: "REG").

    Returns:
        list: List of registration file paths.
    """
    reg_files = []
    for filename in os.listdir(input_folder):
        file_path = os.path.join(input_folder, filename)
        if os.path.isfile(file_path) and reg_suffix in filename:
            reg_files.append(file_path)
    return reg_files

def extract_transform_from_dicom(reg_file_path):
    """
    Extract the transformation matrix from a DICOM registration file
    and convert it to a SimpleITK Transform.

    Args:
        reg_file_path (str): Path to the DICOM registration file.

    Returns:
        sitk.Transform: The extracted transform as a SimpleITK object.
    """
    # Load the DICOM file
    dicom_data = pydicom.dcmread(reg_file_path)

    # Check for RegistrationSequence or MatrixRegistrationSequence
    if hasattr(dicom_data, 'RegistrationSequence'):
        reg_sequence = dicom_data.RegistrationSequence
        for item in reg_sequence:
            if hasattr(item, 'MatrixRegistrationSequence'):
                matrix_seq = item.MatrixRegistrationSequence
                for matrix_item in matrix_seq:
                    if hasattr(matrix_item, 'MatrixSequence'):
                        # Extract the transformation matrix
                        matrix = matrix_item.MatrixSequence[0].FrameOfReferenceTransformationMatrix

                        # Reshape into 3x3 or 4x4 matrix
                        transform_matrix = np.array(matrix).reshape(4, 4)

                        # Convert to SimpleITK Transform
                        sitk_transform = sitk.AffineTransform(3)
                        sitk_transform.SetMatrix(transform_matrix[:3, :3].flatten())  # Rotation/Scaling
                        sitk_transform.SetTranslation(transform_matrix[:3, 3])  # Translation
                        return sitk_transform

    raise ValueError(f"No usable transform found in file: {reg_file_path}")

def separated_series_to_nifti(dicom_folder, output_folder):
    # For each folder in the dicom_folder, convert the dicom files to nifti files
    for folder in os.listdir(dicom_folder):
        dicom2nifti.convert_directory(
            os.path.join(dicom_folder, folder),
            output_folder,
            compression=True,
            reorient=True
        )

def dicom_registration_to_txt(input_folder, output_folder):
    # this function turns the dicom file "REG*" into a txt file that contains all the information.
    # Load the DICOM file
    reg_file_path = find_registration_files(input_folder)[0]
    dicom_data = pydicom.dcmread(reg_file_path)
    output_file = os.path.join(output_folder, f'{os.path.basename(input_folder)}_registration.txt')

    # Check for RegistrationSequence or MatrixRegistrationSequence
    if hasattr(dicom_data, 'RegistrationSequence'):
        reg_sequence = dicom_data.RegistrationSequence
        for item in reg_sequence:
            if hasattr(item, 'MatrixRegistrationSequence'):
                matrix_seq = item.MatrixRegistrationSequence
                for matrix_item in matrix_seq:
                    if hasattr(matrix_item, 'MatrixSequence'):
                        # Extract the transformation matrix
                        matrix = matrix_item.MatrixSequence[0].FrameOfReferenceTransformationMatrix
                        with open(output_file, 'w') as f:
                            for i in range(4):
                                f.write(' '.join([str(x) for x in matrix]) + '\n')
                        print(f"Registration matrix saved to: {output_file}")
                        return

def merge_cbcts_with_transforms(cbct_files, transform_files, output_file):
    """
    Merge CBCT volumes into a single larger volume, correctly positioned using transformations.

    Args:
        cbct_files (list): List of file paths to CBCT volumes (.nii.gz or similar).
        transform_files (list): List of file paths to corresponding registration transforms.
        output_file (str): Path to save the merged volume.
    """
    # Read all CBCT images and transforms
    cbct_images = [sitk.ReadImage(f) for f in cbct_files]
    transforms = [sitk.ReadTransform(t) for t in transform_files]

    # Define the output image space (large enough to fit all CBCTs)
    # Start with the first image as a reference
    reference_image = cbct_images[0]
    combined_size = np.array(reference_image.GetSize())

    # Expand the image space based on the transformations
    for i, (cbct, transform) in enumerate(zip(cbct_images, transforms)):
        # Transform the corner points of the current CBCT to world coordinates
        corners = [
            cbct.TransformIndexToPhysicalPoint((0, 0, 0)),
            cbct.TransformIndexToPhysicalPoint((cbct.GetSize()[0]-1, cbct.GetSize()[1]-1, cbct.GetSize()[2]-1)),
        ]
        transformed_corners = [transform.TransformPoint(corner) for corner in corners]

        # Update the combined image bounds
        min_corner = np.min(transformed_corners, axis=0)
        max_corner = np.max(transformed_corners, axis=0)
        combined_size = np.maximum(combined_size, max_corner - min_corner)

    # Define the merged image volume
    output_spacing = reference_image.GetSpacing()
    output_origin = reference_image.GetOrigin()
    output_direction = reference_image.GetDirection()
    combined_size = np.ceil(combined_size / output_spacing).astype(int)
    merged_image = sitk.Image(tuple(combined_size), sitk.sitkFloat32)
    merged_image.SetSpacing(output_spacing)
    merged_image.SetOrigin(output_origin)
    merged_image.SetDirection(output_direction)

    # Resample and insert each CBCT into the merged image
    for cbct, transform in zip(cbct_images, transforms):
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(merged_image)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetTransform(transform)
        resampled_cbct = resampler.Execute(cbct)

        # Combine the resampled CBCT with the merged image
        merged_array = sitk.GetArrayFromImage(merged_image)
        cbct_array = sitk.GetArrayFromImage(resampled_cbct)

        # Simple merging: Take the maximum intensity value at each voxel
        merged_array = np.maximum(merged_array, cbct_array)

        # Update the merged image
        merged_image = sitk.GetImageFromArray(merged_array)
        merged_image.CopyInformation(resampled_cbct)

    # Save the merged image
    sitk.WriteImage(merged_image, output_file)
    print(f"Merged CBCT volume saved to: {output_file}")

def merge_dicom_series_after_registration(dicom_folders, reg_files_paths, output_path):
    # Read the DICOM series and apply registration
    cbct_volumes = []
    for i, dicom_folder in enumerate(dicom_folders):
        print(f"Processing series {i + 1}")
        volume = read_dicom_series(dicom_folder, )
        if i == 0:
            fixed_volume = volume  # Use the first series as the reference
            cbct_volumes.append(fixed_volume)
        else:
            transform = extract_transform_from_dicom(reg_files_paths[i - 1])
            transformed_volume = apply_registration(fixed_volume, volume, transform)
            cbct_volumes.append(transformed_volume)

    # Merge all volumes into a single CBCT
    merged_cbct = merge_volumes(cbct_volumes)

    # Save the result
    save_combined_volume(merged_cbct, output_path)
    print(f"Merged CBCT saved at {output_path}")

def register_and_merge_cbct_regions(cbct_paths, ct_path, output_path):
    ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)
    merged_array = np.zeros(sitk.GetArrayFromImage(ct).shape, dtype=np.float32)

    for i, cbct_path in enumerate(cbct_paths):
        print(f"Registering region {i+1}/{len(cbct_paths)}")

        cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)

        # Registration setup
        registration_method = sitk.ImageRegistrationMethod()
        registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        registration_method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.5, minStep=1e-4, numberOfIterations=150)
        registration_method.SetInterpolator(sitk.sitkLinear)

        initial_transform = sitk.CenteredTransformInitializer(ct, cbct, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
        registration_method.SetInitialTransform(initial_transform, inPlace=False)

        final_transform = registration_method.Execute(ct, cbct)

        # Resample CBCT region into CT grid
        resampled_cbct = sitk.Resample(cbct, ct, final_transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)

        # Merge using max intensity
        resampled_array = sitk.GetArrayFromImage(resampled_cbct)
        merged_array = np.maximum(merged_array, resampled_array)

    # Final merge
    merged_image = sitk.GetImageFromArray(merged_array)
    merged_image.CopyInformation(ct)
    sitk.WriteImage(merged_image, output_path)
    print(f"Final merged CBCT written to: {output_path}")

def resample_cbct_regions_into_ct(cbct_paths, ct_path, output_path):
    """
    Resample disconnected CBCT regions into the voxel grid of a reference CT scan,
    using each region's original transform (origin, spacing, direction).
    """
    # Load CT as the reference grid
    ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)
    merged_array = np.zeros(sitk.GetArrayFromImage(ct).shape, dtype=np.float32)

    for i, cbct_path in enumerate(cbct_paths):
        print(f"Placing CBCT region {i+1}/{len(cbct_paths)} into CT grid...")

        cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)

        # No transform applied (identity) — we just resample into CT's grid
        identity_transform = sitk.Transform()

        resampled_cbct = sitk.Resample(
            cbct,
            ct,  # Target grid (voxel spacing, size, direction)
            identity_transform,  # No change to original placement
            sitk.sitkLinear,
            defaultPixelValue=0.0,
            outputPixelType=sitk.sitkFloat32
        )

        # Combine by taking max intensity (you can average or blend differently)
        cbct_array = sitk.GetArrayFromImage(resampled_cbct)
        merged_array = np.maximum(merged_array, cbct_array)

    # Create final merged image
    merged_image = sitk.GetImageFromArray(merged_array)
    merged_image.CopyInformation(ct)
    sitk.WriteImage(merged_image, output_path)

    print(f"✅ CBCT regions placed into CT space and saved at: {output_path}")

def read_dicom_reg_transform(reg_path):
    """Extract a rigid or affine transform from a DICOM REG file."""
    ds = pydicom.dcmread(reg_path)
    # Assumes a simple affine or rigid transform in MatrixRegistrationSequence
    reg_seq = ds.RegistrationSequence[0]
    matrix_seq = reg_seq.MatrixRegistrationSequence[0]
    matrix_values = list(matrix_seq.MatrixSequence[0].FrameOfReferenceTransformationMatrix)

    # Convert flat list to 4x4 matrix
    transform_matrix = np.array(matrix_values).reshape(4, 4)

    # Build SimpleITK AffineTransform (3D)
    sitk_tx = sitk.AffineTransform(3)  # NOT sitk.Transform(3, sitk.sitkAffine)
    sitk_tx.SetMatrix(transform_matrix[:3, :3].flatten())
    sitk_tx.SetTranslation(transform_matrix[:3, 3])

    print(">>> Transform debug:")
    print("Type:", type(sitk_tx))
    print("Matrix length:", len(sitk_tx.GetMatrix()))
    print("Transform.GetParameters() length:", len(sitk_tx.GetParameters()))
    return sitk_tx

def apply_transforms_and_merge(cbct_paths, reg_paths, ct_path, output_path):
    """
    Resample CBCT regions using their associated REG files into the voxel grid of a CT volume.
    """
    ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)
    ct = drop_singleton_channel_dimension(ct)
    merged_array = np.zeros(sitk.GetArrayFromImage(ct).shape, dtype=np.float32)

    for cbct_path, reg_path in zip(cbct_paths, reg_paths):
        print(f"Processing {cbct_path} with transform {reg_path}")

        cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)
        transform = read_dicom_reg_transform(reg_path)

        print(f'Dimensions of the cbct and ct images{cbct.GetSize() , ct.GetSize()}')

        # Resample CBCT into CT grid using the transform
        resampled_cbct = sitk.Resample(
            cbct,
            ct,  # target image (defines grid)
            transform,
            sitk.sitkLinear,
            0.0,
            cbct.GetPixelID()
        )

        #resampled_cbct = resample_image_to_ct_grid(cbct, ct, transform)

        cbct_array = sitk.GetArrayFromImage(resampled_cbct)
        merged_array = np.maximum(merged_array, cbct_array)

    # Convert final array back to image and copy CT's geometry
    merged_image = sitk.GetImageFromArray(merged_array)
    merged_image.CopyInformation(ct)
    sitk.WriteImage(merged_image, output_path)
    print(f"✅ Merged CBCT regions saved at: {output_path}")

def drop_singleton_channel_dimension(image):
    if image.GetDimension() == 4 and image.GetSize()[-1] == 1:
        extractor = sitk.ExtractImageFilter()
        size = list(image.GetSize())
        size[-1] = 0  # collapse last dimension

        index = [0, 0, 0, 0]
        extractor.SetSize(size)
        extractor.SetIndex(index)

        image_3d = extractor.Execute(image)
        print("✅ Dropped 4D to 3D:", image_3d.GetSize())
        return image_3d
    else:
        return image

def resample_image_to_ct_grid(moving_image, fixed_image, transform):
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_image)
    resampler.SetTransform(transform)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetOutputPixelType(moving_image.GetPixelID())

    return resampler.Execute(moving_image)

def rigid_register_cbct_to_ct(cbct_image, ct_image, shrink_factors=[4,2,1], smoothing_sigmas=[2,1,0]):
    # Ensure float32 for accuracy
    cbct = sitk.Cast(cbct_image, sitk.sitkFloat32)
    ct = sitk.Cast(ct_image, sitk.sitkFloat32)

    # Initial transform guess: align image centers
    initial_transform = sitk.CenteredTransformInitializer(
        ct, cbct,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )

    registration_method = sitk.ImageRegistrationMethod()

    # Similarity metric
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)

    # Optimizer
    registration_method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=1e-4,
        numberOfIterations=200,
        gradientMagnitudeTolerance=1e-6
    )

    # Interpolation
    registration_method.SetInterpolator(sitk.sitkLinear)

    # Multi-resolution
    registration_method.SetShrinkFactorsPerLevel(shrink_factors)
    registration_method.SetSmoothingSigmasPerLevel(smoothing_sigmas)
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    # Initialize with identity / center-alignment
    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    # Run registration
    final_transform = registration_method.Execute(ct, cbct)

    print("Final metric value:", registration_method.GetMetricValue())
    print("Optimizer stop condition:", registration_method.GetOptimizerStopConditionDescription())

    # Resample CBCT into CT space
    resampled_cbct = sitk.Resample(
        cbct,
        ct,  # reference image defines voxel grid
        final_transform,
        sitk.sitkLinear,
        0.0,
        cbct.GetPixelID()
    )

    return resampled_cbct, final_transform


def glue_cbcts_resampled_to_ct(cbct_paths, ct_path, output_path):
    ct = sitk.ReadImage(ct_path)
    ct = drop_singleton_channel_dimension(ct)
    ct_array = sitk.GetArrayFromImage(ct)
    ct_size = ct_array.shape  # [Z, Y, X]

    # Stack all CBCTs along Z
    cbct_arrays = [sitk.GetArrayFromImage(sitk.ReadImage(p)) for p in cbct_paths]
    stacked_cbct = np.concatenate(cbct_arrays, axis=0)  # Full stack

    # Convert to image
    stacked_image = sitk.GetImageFromArray(stacked_cbct)

    # Match spacing and orientation to CT
    stacked_image.SetSpacing(ct.GetSpacing())
    stacked_image.SetDirection(ct.GetDirection())
    stacked_image.SetOrigin(ct.GetOrigin())

    # Resample to CT shape
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct)
    resampler.SetSize(ct.GetSize())
    resampler.SetOutputSpacing(ct.GetSpacing())
    resampler.SetOutputOrigin(ct.GetOrigin())
    resampler.SetOutputDirection(ct.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampled_cbct = resampler.Execute(stacked_image)

    sitk.WriteImage(resampled_cbct, output_path)
    print(f"✅ CBCT regions stacked and resampled to CT space saved at: {output_path}")


def glue_cbct_regions(cbct_paths, output_path, reference_image_path=None):
    glued_arrays = []
    ref_spacing = None
    ref_direction = None
    ref_origin = None

    for i, cbct_path in enumerate(cbct_paths):
        cbct = sitk.ReadImage(cbct_path)
        cbct_array = sitk.GetArrayFromImage(cbct)

        print(f"🔗 Adding CBCT {i+1}/{len(cbct_paths)}: shape = {cbct_array.shape}")

        glued_arrays.append(cbct_array)

        # Capture reference image info from first CBCT or provided CT
        if i == 0 and reference_image_path is None:
            ref_spacing = cbct.GetSpacing()
            ref_direction = cbct.GetDirection()
            ref_origin = cbct.GetOrigin()

    # Optionally use CT for spatial metadata
    if reference_image_path:
        ref_image = sitk.ReadImage(reference_image_path)
        ref_spacing = ref_image.GetSpacing()
        ref_direction = ref_image.GetDirection()
        ref_origin = ref_image.GetOrigin()

    # Stack along Z
    glued_array = np.concatenate(glued_arrays[::-1], axis=0)  # shape [Z_total, Y, X]
    glued_image = sitk.GetImageFromArray(glued_array)

    # Set spacing info
    if ref_spacing:
        glued_image.SetSpacing(ref_spacing)
    if ref_direction:
        glued_image.SetDirection(ref_direction)
    if ref_origin:
        glued_image.SetOrigin(ref_origin)

    sitk.WriteImage(glued_image, output_path)
    print(f"✅ Glued CBCT volume saved at: {output_path}")


def register_cbct_to_ct(cbct_path, ct_path, reg_path, output_path):
    """
    Register a CBCT volume to a CT volume using a registration file.

    Args:
        cbct_path (str): Path to the CBCT .nii.gz file.
        ct_path (str): Path to the CT .nii.gz file.
        reg_path (str): Path to the registration DICOM file.
        output_path (str): Path to save the registered CBCT .nii.gz file.
    """
    # Load the CBCT and CT images
    cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)
    ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)

    # Extract the transformation matrix from the registration file
    ds = pydicom.dcmread(reg_path)
    reg_seq = ds.RegistrationSequence[0]
    matrix_seq = reg_seq.MatrixRegistrationSequence[0]
    matrix_values = list(matrix_seq.MatrixSequence[0].FrameOfReferenceTransformationMatrix)

    # Convert flat list to 4x4 matrix
    transform_matrix = np.array(matrix_values).reshape(4, 4)

    # Build SimpleITK AffineTransform (3D)
    sitk_transform = sitk.AffineTransform(3)
    sitk_transform.SetMatrix(transform_matrix[:3, :3].flatten())
    sitk_transform.SetTranslation(transform_matrix[:3, 3])

    # Resample CBCT into CT space
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct)  # Ensure CT is the reference grid
    resampler.SetTransform(sitk_transform)  # Apply the correct transformation
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1000)  # Set a distinct default value for empty space
    resampled_cbct = resampler.Execute(cbct)

    # Save the registered CBCT
    sitk.WriteImage(resampled_cbct, output_path)
    print(f"Registered CBCT saved to: {output_path}")

def elastix_register_cbct_to_ct(cbct_path, ct_path, output_path, elastix_params_path):
    """
    Register a CBCT volume to a CT volume using the elastix library.

    Args:
        cbct_path (str): Path to the CBCT .nii.gz file.
        ct_path (str): Path to the CT .nii.gz file.
        output_path (str): Path to save the registered CBCT .nii.gz file.
        elastix_params_path (str): Path to the elastix parameter file (e.g., rigid registration).
    """
    # Load the CBCT and CT images
    cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)
    ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)

    # Set up the elastix image filter
    elastix_image_filter = sitk.ElastixImageFilter()
    elastix_image_filter.SetFixedImage(ct)
    elastix_image_filter.SetMovingImage(cbct)
    elastix_image_filter.SetParameterMap(sitk.ReadParameterFile(elastix_params_path))

    # Perform the registration
    elastix_image_filter.Execute()

    # Get the registered image
    registered_cbct = elastix_image_filter.GetResultImage()

    # Save the registered CBCT
    sitk.WriteImage(registered_cbct, output_path)
    print(f"Registered CBCT saved to: {output_path}")

# cbct_path = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\2.nii.gz"
# ct_path = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\ct.nii.gz"
# output_path = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\registered_cbct.nii.gz",
#
# cbct = sitk.ReadImage(cbct_path, sitk.sitkFloat32)
# ct = sitk.ReadImage(ct_path, sitk.sitkFloat32)
#
# resampled_cbct, transform = rigid_register_cbct_to_ct(cbct, ct)
#
# sitk.WriteImage(resampled_cbct, output_path)

# Example usage
# cbct_paths=[
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\2.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\7.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\12.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\17.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\22.nii.gz"
#     ]
#
# reg_paths = [
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\2.dcm",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\7.dcm",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\12.dcm",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\17.dcm",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\22.dcm"
#     ]
#
# ct_path="C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\ct.nii.gz",
# output_path="C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\cbct.nii.gz"
# glue_cbct_regions(cbct_paths, output_path)
#apply_transforms_and_merge(cbct_paths, reg_paths, ct_path, output_path)

# resample_cbct_regions_into_ct(
#     cbct_paths=[
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\2.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\7.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\12.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\17.nii.gz",
#         "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\22.nii.gz"
#     ],
#     ct_path="C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\ct.nii.gz",
#     output_path="C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_nifti\\cbct.nii.gz"
# )


# # Input and output paths
# input_folder = "C:\\Users\\pc\\Desktop\\dd6c2d3f_cbct\\dd6c2d3f"  # Replace with your input folder
# output_base_folder = "C:\\Users\\pc\\Desktop\\dd6c2d3f_cbct_separated"    # Replace with your output folder

def process_dicom_to_nifti_direct(input_folder, nifti_output_folder, reg_suffix="REG"):
    """
    Process DICOM files directly into NIFTI files without saving separated DICOM files.

# Run the separation of the different dicom series into folders
# series_to_reg_map = separate_dicom_series(input_folder, output_base_folder)
#
# # Output the mapping for reference
# print("\nSeries to Registration File Mapping:")
# for series_uid, reg_file in series_to_reg_map.items():
#     print(f"Series UID: {series_uid} -> Registration File: {reg_file}")
#
# Convert the separated dicom series and their registration files and merge them.
# input_folder = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9"  # Replace with your input folder
# output_base_folder = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_separated"    # Replace with your output folder
#
# dicom_folders = [os.path.join(output_base_folder, folder) for folder in os.listdir(output_base_folder)]
# reg_files_paths = []
# for folder in dicom_folders:
#     reg_files_paths.append(find_registration_files(folder)[0])

# output_path = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\POLIMI\\AUTOMI\\CBCT_Anonym\\0c8aeb38b9_separated\\separated_cbct.nii.gz"
# merge_dicom_series_after_registration(dicom_folders, reg_files_paths, output_path)
#
#Convert the separated dicom files into nifti files and convert their registration files into txt files
# separated_patient_folder = "C:\\Users\\pc\\Desktop\\dd6c2d3f\\torace"
# output_nifti_folder = "C:\\Users\\pc\\Desktop\\dd6c2d3f_ct_nifti"
# output_txt_folder = "C:\\Users\\pc\\Documents\\GitHub\\automi_segmentation\\dataset_management"
    Args:
        input_folder (str): Path to the folder with combined DICOM files.
        nifti_output_folder (str): Path to the folder where NIFTI files will be saved.
        reg_suffix (str): Unique identifier for registration files in their names (default: "REG").
    """
    # Dictionary to hold files grouped by Series Instance UID
    series_files = defaultdict(list)

    # Iterate through all files in the input folder
    for filename in os.listdir(input_folder):
        file_path = os.path.join(input_folder, filename)
        if os.path.isfile(file_path):
            try:
                # Check if the file is not a registration file
                if reg_suffix not in filename:
                    # Read the DICOM file metadata
                    dicom_data = pydicom.dcmread(file_path, stop_before_pixels=True)
                    # Get the Series Instance UID
                    series_uid = dicom_data.SeriesInstanceUID
                    # Add the file to the corresponding series
                    series_files[series_uid].append(file_path)
            except Exception as e:
                print(f"Skipping non-DICOM file: {filename}, Error: {e}")

    # Convert each series directly to NIFTI
    for series_uid, files in series_files.items():
        # Create a folder for the patient in the NIFTI output folder
        patient_folder = os.path.join(nifti_output_folder, series_uid)
        os.makedirs(patient_folder, exist_ok=True)

        # Convert the DICOM series to NIFTI
        dicom2nifti.convert_directory(
            input_folder=os.path.dirname(files[0]),
            output_folder=patient_folder,
            compression=True,
            reorient=True
        )

    print("DICOM files have been directly converted to NIFTI format.")


# Convert the separated dicom files into nifti files and convert their registration files into txt files
input_folder = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\POLIMI\\AUTOMI\\CBCT_Anonym\\"
nifti_output_folder = "C:\\Users\\pc\\OneDrive - Politecnico di Milano\POLIMI\\AUTOMI\\AUTOMI_CBCT_inpainting_Dataset\\cbct_nifti"

#separated_series_to_nifti(separated_patient_folder, output_nifti_folder)
for folder in os.listdir(separated_patient_folder):
    reg_folder_path = os.path.join(separated_patient_folder, folder)
    dicom_registration_to_txt(reg_folder_path, output_txt_folder)


register_cbct_to_ct(
    cbct_path='C:\\Users\\pc\\Desktop\\dd6c2d3f_cbct_nifti\\cbct_hd_2.nii.gz',
    ct_path='C:\\Users\\pc\\Desktop\\dd6c2d3f_ct_nifti\\ct_hdn.nii.gz',
    reg_path='C:\\Users\\pc\\Desktop\\dd6c2d3f_cbct_separated\\RE.dd6c2d3f.ONLINEMATCH_7.dcm',
    output_path='C:\\Users\\pc\\Desktop\\dd6c2d3f_cbct_nifti_registered\\cbct_hd_2_registered.nii.gz'
)
