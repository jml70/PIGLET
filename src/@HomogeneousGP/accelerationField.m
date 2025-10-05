function a_four = accelerationField(obj, u_four)
    % compute material derivative (acceleration) field from 
    % velocity field represented by weights
    %   a(x) = (u.grad)u + nu*laplace(u)
    % where u(x) = Phi(x)*weights
    % and Phi(x) is the design matrix (Fourier basis functions)
    %
    % Input:
    %   weights     (3,T,n_x(1),n_x(2),n_x(3)) double
    %               process weights for each Fourier mode
    % Output:
    %   aweights   (3,T,n_x(1),n_x(2),n_x(3)) double
    %               acceleration weights for each Fourier mode

    arguments
        obj     (1,1)       HomogeneousGP
        u_four  (3,:,:,:,:) double 
    end
    T = size(u_four,2); % number of realisations

    %% compute (u.grad)u in physical space
    % transform to physical space
    u_phys      = ifft(ifft(ifft(u_four,[],5),[],4),[],3,'symmetric'); % 3,T,n1,n2,n3
    % compute gradients in physical space
    u_phys_x1   = 1i * reshape(obj.k1vec, [1,1,obj.n_x(1),1,1]) .* u_four; % 3,T,n1,n2,n3
    u_phys_x2   = 1i * reshape(obj.k2vec, [1,1,1,obj.n_x(2),1]) .* u_four; % 3,T,n1,n2,n3
    u_phys_x3   = 1i * reshape(obj.k3vec, [1,1,1,1,obj.n_x(3)]) .* u_four; % 3,T,n1,n2,n3
    u_phys_x1   = ifft(ifft(ifft(u_phys_x1,[],5),[],4),[],3,'symmetric'); % 3,T,n1,n2,n3
    u_phys_x2   = ifft(ifft(ifft(u_phys_x2,[],5),[],4),[],3,'symmetric'); % 3,T,n1,n2,n3
    u_phys_x3   = ifft(ifft(ifft(u_phys_x3,[],5),[],4),[],3,'symmetric'); % 3,T,n1,n2,n3
    % compute (u.grad)u
    a_phys      = u_phys_x1 .* u_phys(1,:,:,:,:) + ...
                  u_phys_x2 .* u_phys(2,:,:,:,:) + ...   
                  u_phys_x3 .* u_phys(3,:,:,:,:); % 3,T,n1,n2,n3

    
    %% transform back to fourier space
    a_four      = fft(fft(fft(a_phys,[],3),[],4),[],5);
    % project to divergence-free field
    [k1m,k2m,k3m] = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kmat = cat(4, k1m, k2m, k3m); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3
    k2   = shiftdim(sum(kmat.^2, 4),-2); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kmat = permute(kmat, [4 5 1 2 3]); % 3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kikj = kmat .* permute(kmat, [2 1 3 4 5]); % 3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    a_four = pagemtimes(kikj, 'none', a_four, 'none') ./ k2; % 3,T,n1,n2,n3
    a_four(:,:,1,1,1) = 0; % zero mode has zero acceleration

    %% add viscous term nu*laplace(u)
    lap_u_four  = reshape(-obj.k1vec.^2, [1,1,obj.n_x(1),1,1]) .* u_four + ...
                + reshape(-obj.k2vec.^2, [1,1,1,obj.n_x(2),1]) .* u_four + ...
                + reshape(-obj.k3vec.^2, [1,1,1,1,obj.n_x(3)]) .* u_four; % 3,T,n1,n2,n3
    a_four      = a_four + obj.nu * lap_u_four; % 3,T,n1,n2,n3
    