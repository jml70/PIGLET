function u_fourier = turtle_read_checkpoint_velocity_fourier(checkpoint_file, iter)
	% u_fourier = turtle_read_checkpoint_velocity_fourier(checkpoint_file, iter)
	%
	% read fourier space representation of velocity field from TurTLE checkpoint file
	%
	% TurTLE checkpoint file format is HDF5 file with complex-valued fields
    % /vorticity/complex/<iter>
    % these are consistent with numpy memoryview of
	% Fourier space representations of 3D vector fields consist of contiguous arrays,
	% with the shape (ny, nz, nx/2+1, 3): ky is the slowest coordinate, kx the fastest;
	% each triplet of 3 complex numbers is then the (x,y,z) components
	%
	% Input:
	%	fname	file name to checkpoint file
    %   iter    iteration to load from checkpoint
	%
	% Output:
	%	u_fourier complex-valued array of size (N/2+1,N,N,3)
    %           corresponding to (x,y,z,component)
    %           containing the real space representation of the vorticity field
	
	%% read fourier space representation of vorticity field
    w_fourier   = turtle_read_checkpoint_vorticity_fourier(checkpoint_file, iter);
    N           = size(w_fourier,2);
    
    %% evaluate Biot-Savart law
    % define wavenumber vector
    kx          = (0:N/2)';
    ky          = [0:N/2, (-N/2+1):1:-1];
    kz          = reshape(ky,[1 1 N]);
    % evaluate biot-savart relation
    u_fourier   = cat(4, ky.*w_fourier(:,:,:,3) - kz.*w_fourier(:,:,:,2), ...
                         kz.*w_fourier(:,:,:,1) - kx.*w_fourier(:,:,:,3), ...
                         kx.*w_fourier(:,:,:,2) - ky.*w_fourier(:,:,:,1));
    u_fourier   = 1i*u_fourier ./ (kx.^2 + ky.^2 + kz.^2);
    % zero energy in mode zero
    u_fourier(1,1,1,:)=0;
end