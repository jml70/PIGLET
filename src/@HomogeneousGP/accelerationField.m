function a_four = accelerationField(obj, u_four)
    % compute material derivative (acceleration) field from 
    % velocity field represented by weights
    %   a(x) = (u.grad)u + nu*laplace(u)
    % where u(x) = Phi(x)*weights
    % and Phi(x) is the design matrix (Fourier basis functions)
    %
    % Input:
    %   weights    (:,T) double
    %               process weights for each Fourier mode
    % Output:
    %   aweights   (3,T,:,:,:) double
    %               acceleration weights for each Fourier mode

    arguments
        obj     (1,1)       HomogeneousGP
        u_four  (3,:,:,:,:)  double 
    end
    T           = size(u_four,2); % number of realisations
    assert(isequal(size(u_four), [3, T, obj.n_x]), ...
        'size of u_four should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));

    %% transform to physical space
    % inverse transform
    u_phys      = ifft(ifft(ifft(u_four,[],5),[],4),[],3,'symmetric'); % 3,T,n1,n2,n3
    
    %% compute convective acceleration in Fourier space
    % compute convective acceleration
    % a_i = d/dx_j (u_j u_i)
    % see Pope (2000) Turbulent Flows, Equation 6.138
    a_four      = 0;
    % define derivative operators in Fourier space
    Dx1         = 1i * reshape(obj.k1vec, [1,1,obj.n_x(1),1,1]); % 1,1,n1,1,1
    Dx2         = 1i * reshape(obj.k2vec, [1,1,1,obj.n_x(2),1]); % 1,1,1,n2,1
    Dx3         = 1i * reshape(obj.k3vec, [1,1,1,1,obj.n_x(3)]); % 1,1,1,1,n3
    Dx          = {Dx1,Dx2,Dx3};
    for j = 1 : 3
        uiuj    = u_phys(j,:,:,:,:).*u_phys; % 3,T,n1,n2,n3
        uiuj    = fft(fft(fft(uiuj,[],5),[],4),[],3); % fourier transform in place
        a_four  = a_four + Dx{j} .* uiuj; % 3,T,n1,n2,n3
    end

    %% solve for the pressure term in Fourier space
    % See Pope (2000) Turbulent Flows, Equation 6.142
    % -i k_i p_four = - rho * i (k_i k_j/|k|^2) * G_j
    % where G_j = d/dx_k (u_k u_j) is the convective acceleration
    % and rho = 1 is the fluid density 
    [k1m,k2m,k3m] = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kmat        = cat(4, k1m, k2m, k3m); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3
    k2          = shiftdim(sum(kmat.^2, 4),-2); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kmat        = permute(kmat, [4 5 1 2 3]); % 3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kikj        = kmat .* permute(kmat, [2 1 3 4 5]); % 3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kikj        = kikj ./ k2; % to unit vector outer product
    a_four      = pagemtimes(kikj, 'none', a_four, 'none'); % 3,T,n1,n2,n3
    a_four(:,:,1,1,1) = 0; % zero mode has zero acceleration

    %% add viscous term nu*laplace(u)
    lap_u_four  = reshape(-obj.k1vec.^2, [1,1,obj.n_x(1),1,1]) .* u_four + ...
                + reshape(-obj.k2vec.^2, [1,1,1,obj.n_x(2),1]) .* u_four + ...
                + reshape(-obj.k3vec.^2, [1,1,1,1,obj.n_x(3)]) .* u_four; % 3,T,n1,n2,n3
    a_four      = a_four + obj.nu * lap_u_four; % 3,T,n1,n2,n
end