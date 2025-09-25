function u = project_solenoidal(u, dx1, dx2, dx3)
    % u0 = project_solenoidal(u, dx1, dx2, dx3)
    % 
    % project velocity field onto nearest solenoidal velocity field
    %
    % Input:
    %   u   (:,:,:,3)   velocity field
    %   dx1 (1,1)       grid spacing in x1 direction
    %   dx2 (1,1)       grid spacing in x2 direction
    %   dx3 (1,1)       grid spacing in x3 direction
    arguments
        u   (:,:,:,3)
        dx1 (1,1)
        dx2 (1,1)
        dx3 (1,1);
    end

    n_grid  = size(u, 1:3);
    
    %% pad symmetric
    %u       = padarray(u, n_grid, 'symmetric', 'post');
    
    %% define wavenumber axis
    k1      = [0 : n_grid(1)/2-1, -n_grid(1)/2:-1] / n_grid(1) * pi/dx1;
    k2      = [0 : n_grid(2)/2-1, -n_grid(2)/2:-1] / n_grid(2) * pi/dx2;
    k3      = [0 : n_grid(3)/2-1, -n_grid(3)/2:-1] / n_grid(3) * pi/dx3;
    
    %% project
    % Fourier transform
    u       = fft(fft(fft(u,[],1),[],2),[],3);
    % remove non-solenoidal part
    [k1m,k2m,k3m] = ndgrid(k1,k2,k3);
    kk      = k1m.^2 + k2m.^2 + k3m.^2;
    khat    = cat(4, k1m, k2m, k3m) ./ sqrt(kk);
    khat(1,1,1,:)=0;% exclude DC
    u_dot_k = dot(khat,u,4);%sum(khat.*u,4);
    u       = u - khat.*u_dot_k;
    % inverse transform
    u       = ifft(ifft(ifft(u,[],1),[],2),[],3,'symmetric');

    %% remove padding
    %u       = u(1:n_grid(1), 1:n_grid(2), 1:n_grid(3), :);
end
