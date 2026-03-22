function Q = pressureField(obj, weights)
    % compute pressure field in Fourier space from process weights
    %
    % Input:
    %   weights     (3,1,n1,n2,n3) double
    %               process weights for each Fourier mode
    % Output:
    %   pweights    (n1,n2,n3) double
    %               pressure field in Fourier space at grid points
    arguments
        obj         (1,1)       HomogeneousGP
        weights     (3,1,:,:,:) double 
    end
    T           = size(weights,2); % number of realisations
    assert(isequal(size(weights), [3, 1, obj.n_x]), ...
        'size of weights should be (3,1,%d,%d,%d)', obj.n_x(1), obj.n_x(2), obj.n_x(3));
    
    %% transform to physical space
    u_phys      = ifft(ifft(ifft(weights,[],5),[],4),[],3);%,'symmetric'); % 3,T,n1,n2,n3
    
    %% compute Q field in physical space
    % Q = A_ij A_ji, Aij = du_i/dx_j
    % define derivative operators in Fourier space
    k1vec       = reshape(obj.k1vec, [1,1,obj.n_x(1),1,1]); % 1,1,n1,1,1
    k2vec       = reshape(obj.k2vec, [1,1,1,obj.n_x(2),1]); % 1,1,1,n2,1
    k3vec       = reshape(obj.k3vec, [1,1,1,1,obj.n_x(3)]); % 1,1,1,1,n3
    Dx          = {1i*k1vec,1i*k2vec,1i*k3vec};
    % zero component at Nyquist frequency if even
    if mod(obj.n_x(1),2) == 0
        Dx{1}(obj.n_x(1)/2+1) = 0;
    end
    if mod(obj.n_x(2),2) == 0
        Dx{2}(obj.n_x(2)/2+1) = 0;
    end
    if mod(obj.n_x(3),2) == 0
        Dx{3}(obj.n_x(3)/2+1) = 0;
    end
    % define function to compute derivative in physical space
    function dudx = Dx_operator(u_phys, i)
        dudx = fft(u_phys, [], i+2);
        dudx = Dx{i} .* dudx;
        dudx = ifft(dudx, [], i+2, 'symmetric');
    end
    Q            = zeros(1, T, obj.n_x(1), obj.n_x(2), obj.n_x(3)); % 1,T,n1,n2,n3
    for i = 1 : 3
        for j = i : 3
            if i == j
                % handle diagonal terms
                dui_dxi = Dx_operator(u_phys(i,:,:,:,:), i);
                Q       = Q + dui_dxi .* dui_dxi;
                clear dui_dxi;
            else
                % handle off-diagonal terms
                dui_dxj = Dx_operator(u_phys(i,:,:,:,:), j);
                duj_dxi = Dx_operator(u_phys(j,:,:,:,:), i);
                Q       = Q + 2 * (dui_dxj .* duj_dxi);
                clear dui_dxj duj_dxi;
            end
        end
    end
    
    %% solve for pressure term in Fourier space
    % fourier transform in place
    Q           = fft(fft(fft(Q,[],5),[],4),[],3); 
    % compute F{Q} / |k|^2
    Q           = Q ./ (k1vec.^2 + k2vec.^2 + k3vec.^2); % 1,1,n1,n2,n3
    Q(1,:,1,1,1)= 0; % set mean to zero

    %% reshape output to n1,n2,n3,T
    Q           = reshape(Q, [T, obj.n_x]); % T,n1,n2,n3
    Q           = permute(Q, [2 3 4 1]); % n1,n2,n3,T
end