function [a_four, gradphi] = accelerationField(obj, u_four, t_four)
    % compute material derivative (acceleration) field from 
    % velocity field represented by weights
    %   a(x) = (u.grad)u + nu*laplace(u)
    % where u(x) = Phi(x)*weights
    % and Phi(x) is the design matrix (Fourier basis functions)
    %
    % optionally, compute the gradient of
    %  phi = sum(aweights .* conj(t_four), [1 3 4 5])
    % with respect to the process weights
    %
    % Input:
    %   u_four     (3,T,:,:,:) double
    %               process weights for each Fourier mode
    %   t_four     (3,T,:,:,:) double, optional
    %               test function in Fourier space
    % Output:
    %   a_four     (3,T,:,:,:) double
    %               acceleration weights for each Fourier mode
    %   gradphi    (3,T,:,:,:) double, optional
    %               gradient of phi with respect to process weights
    %

    arguments
        obj     (1,1)       HomogeneousGP
        u_four  (3,:,:,:,:) double 
        t_four  (3,:,:,:,:) double = []
    end
    T           = size(u_four,2); % number of realisations
    assert(isequal(size(u_four), [3, T, obj.n_x]), ...
        'size of u_four should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    if nargout > 1
        assert(~isempty(t_four), 't_four must be provided to compute gradphi');
        assert(isequal(size(t_four), [3, T, obj.n_x]), ...
            'size of t_four should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    end

    %% ensure conjugate symmetry of input
    ik1p        = [1 obj.n_x(1):-1:2];
    ik2p        = [1 obj.n_x(2):-1:2];
    ik3p        = [1 obj.n_x(3):-1:2];
    u_four      = 0.5*(u_four + conj(u_four(:,:,ik1p,ik2p,ik3p)));
    if ~isempty(t_four)
        t_four  = 0.5*(t_four + conj(t_four(:,:,ik1p,ik2p,ik3p)));
    end

    %% transform to physical space
    u_phys      = ifft(ifft(ifft(u_four,[],5),[],4),[],3);%,'symmetric'); % 3,T,n1,n2,n3
    
    %% compute Q field in physical space
    % Q = A_ij A_ji, Aij = du_i/dx_j
    % define derivative operators in Fourier space
    k1vec       = reshape(obj.k1vec, [1,1,obj.n_x(1),1,1]); % 1,1,n1,1,1
    k2vec       = reshape(obj.k2vec, [1,1,1,obj.n_x(2),1]); % 1,1,1,n2,1
    k3vec       = reshape(obj.k3vec, [1,1,1,1,obj.n_x(3)]); % 1,1,1,1,n3
    Dx          = {1i*k1vec,1i*k2vec,1i*k3vec};
    % zero component at Nyquist frequency if even
    % if mod(obj.n_x(1),2) == 0
    %     Dx{1}(obj.n_x(1)/2+1) = 0;
    % end
    % if mod(obj.n_x(2),2) == 0
    %     Dx{2}(obj.n_x(2)/2+1) = 0;
    % end
    % if mod(obj.n_x(3),2) == 0
    %     Dx{3}(obj.n_x(3)/2+1) = 0;
    % end
    % define function to compute derivative in physical space
    function dudx = Dx_operator(u_phys, i)
        dudx = fft(u_phys, [], i+2);
        dudx = Dx{i} .* dudx;
        dudx = ifft(dudx, [], i+2);%, 'symmetric');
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

    %% solve for the pressure term in Fourier space
    % See Pope (2000) Turbulent Flows, Equation 6.142    
    % dp/dx_i = (1i * k_i / -|k|^2) * F{-A_ij A_ji}
    %assert(isreal(Q), 'expected Q field to be real valued');
    Q           = fft(fft(fft(Q,[],5),[],4),[],3); % fourier transform in place
    % compute -F{Q} / |k|^2
    Q           = -Q ./ (k1vec.^2 + k2vec.^2 + k3vec.^2); % 1,1,n1,n2,n3
    % zero out zero mode to avoid NaN
    Q(:,:,1,1,1) = 0;
    a_four      = zeros(3, T, obj.n_x(1), obj.n_x(2), obj.n_x(3)); % 3,T,n1,n2,n3
    a_four(1,:,:,:,:) = Dx{1} .* Q;
    a_four(2,:,:,:,:) = Dx{2} .* Q;
    a_four(3,:,:,:,:) = Dx{3} .* Q;
    clear Q;

    %% add viscous term nu*laplace(u)
    % lap_u_four  = reshape(-obj.k1vec.^2, [1,1,obj.n_x(1),1,1]) .* u_four + ...
    %             + reshape(-obj.k2vec.^2, [1,1,1,obj.n_x(2),1]) .* u_four + ...
    %             + reshape(-obj.k3vec.^2, [1,1,1,1,obj.n_x(3)]) .* u_four; % 3,T,n1,n2,n3
    % a_four      = a_four + obj.nu * lap_u_four; % 3,T,n1,n2,n
    a_four        = a_four + reshape(-obj.nu * obj.k1vec.^2, [1,1,obj.n_x(1),1,1]) .* u_four;
    a_four        = a_four + reshape(-obj.nu * obj.k2vec.^2, [1,1,1,obj.n_x(2),1]) .* u_four;
    a_four        = a_four + reshape(-obj.nu * obj.k3vec.^2, [1,1,1,1,obj.n_x(3)]) .* u_four;
    % ensure conjugate symmetry of result
    a_four      = 0.5*(a_four + conj(a_four(:,:,ik1p,ik2p,ik3p)));

    %% add mean body force
    % mean body force is added in Fourier space as a delta function at zero wavenumber, 
    % scaled by the number of grid points to ensure correct normalisation in physical space
    a_four(:,:,1,1,1) = a_four(:,:,1,1,1) ...
                      + obj.meanBodyForce * prod(obj.n_x);

    %% compute gradient if requested
    if nargout < 2
        return;
    end
    % compute gradient with respect to process weights for viscous term
    gradphi     = obj.nu * conj(t_four) .* reshape(-obj.k1vec.^2, [1,1,obj.n_x(1),1,1]) ...
                + obj.nu * conj(t_four) .* reshape(-obj.k2vec.^2, [1,1,1,obj.n_x(2),1]) ...
                + obj.nu * conj(t_four) .* reshape(-obj.k3vec.^2, [1,1,1,1,obj.n_x(3)]); % 3,T,n1,n2,n3
    % compute test function for Q field term
    Q_test      = t_four(1,:,:,:,:) .* (1i*k1vec) ...
                + t_four(2,:,:,:,:) .* (1i*k2vec) ...
                + t_four(3,:,:,:,:) .* (1i*k3vec);
    Q_test      = Q_test ./ (k1vec.^2 + k2vec.^2 + k3vec.^2);
    Q_test(:,:,1,1,1) = 0; % zero out sensitivity for DC mode
    Q_test      = ifft(ifft(ifft(Q_test,[],5),[],4),[],3);
    clear t_four;
    
    % loop over velocity gradient components in Q field
    % Q = A11^2 + A22^2 + A33^2 + 2(A12A21 + A13A31 + A23A32)
    % dQ/dU = 2 A11 dA11/dU + 2 A22 dA22/dU + 2 A33 dA33/dU
    %       + 2 A12 dA21/dU + 2 A21 dA12/dU
    %       + 2 A13 dA31/dU + 2 A31 dA13/dU
    %       + 2 A23 dA32/dU + 2 A32 dA23/dU
    for i = 1 : 3
        for j = 1 : 3
            % compute A_ij = dui/dxj
            A_ij        = Dx_operator(u_phys(i,:,:,:,:), j);
            % compute gradient with respect to A_ji
            A_ji_test   = conj(Q_test) .* A_ij;
            clear A_ij;
            % Fourier transform
            A_ji_test_ft= ifft(ifft(ifft(A_ji_test,[],5),[],4),[],3);
            clear A_ji_test;
            % compute contribution to gradphi
            gradphi(j,:,:,:,:) = gradphi(j,:,:,:,:) + 2 * A_ji_test_ft .* Dx{i} * prod(obj.n_x);
            clear A_ji_test_ft;
        end
    end
    % ensure conjugate symmetry of the result
    gradphi = 0.5*(gradphi + conj(gradphi(:,:,ik1p,ik2p,ik3p)));
    %gradphi=conj(gradphi);
end