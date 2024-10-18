function delu = lap(u,dx,dy,dz)
    % laplacian = lap(u,dx,dy,dz)
    % evaluate the laplacian of the velocity field u
    % 
    % Input:
    %   u       (nx,ny,nz,3)    velocity field
    %   dx      (1,1)           spacing between grid elements in x direction
    %   dy      (1,1)
    %   dz      (1,1)
    % Output:
    %   delu    (nx,ny,nz,3)
    arguments
        u       (:,:,:,3)
        dx      (1,1) = 1
        dy      (1,1) = 1
        dz      (1,1) = 1
    end

    delu = u;
    for c = 1 : size(u,4)
        delu(:,:,:,c) = 6*del2(u(:,:,:,c), dy, dx, dz);% input is in ndgrid format
    end
end