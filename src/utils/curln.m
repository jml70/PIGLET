function omega = curln(u, dx, dy, dz)
    % omega = curln(u,dx,dy,dz)
    % evaluate the curl of the velocity field u
    % 
    % Input:
    %   u   (nx,ny,nz,3)    velocity field
    %   dx  (1,1)           spacing between grid elements in x direction
    %   dy  (1,1)
    %   dz  (1,1)
    % Output:
    %   w   (nx,ny,nz,3)
    arguments
        u       (:,:,:,3)
        dx      (1,1) = 1
        dy      (1,1) = 1
        dz      (1,1) = 1
    end
    n_grid      = size(u, 1:3);
    vgt         = zeros([n_grid, 3, 3]);
    [vgt(:,:,:,:,1), vgt(:,:,:,:,2), vgt(:,:,:,:,3)] = ...
        gradient_o2(u, dx, dy, dz);
    omega       = cat(4, ...
        vgt(:,:,:,3,2)-vgt(:,:,:,2,3), ...
        vgt(:,:,:,1,3)-vgt(:,:,:,3,1), ...
        vgt(:,:,:,2,1)-vgt(:,:,:,1,2));
end
    
