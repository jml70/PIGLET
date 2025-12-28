function a_weights = accelerationField(obj, u_weights)
    % compute material derivative (acceleration) field from 
    % velocity field represented by weights
    %
    % a(x) = du/dt + u.grad(u) = - grad(p) + nu*laplace(u)
    %
    % where u(x) = Phi(x)*weights
    % and Phi(x) is the design matrix (Spline/Fourier basis functions)
    % and p(x) is the pressure field, determined by satisfying the incompressibility
    % constraint div(u) = 0
    %
    % Input:
    %   u_weights  (n_spline,3,n_k2,n_k3,T) double
    %               process weights for velocity field
    % Output:
    %   aweights   (n_spline,3,n_k2,n_k3,T) double
    %               weights for acceleration field
    arguments
        obj         (1,1)       ChannelGP
        u_weights   (:,3,:,:,:)  double 
    end
    T           = size(u_weights,5); % number of realisations
    assert(size(u_weights,1) == obj.n_basis ...
        && size(u_weights,3) == obj.n_k2 ...
        && size(u_weights,4) == obj.n_k3, ...
        'size of u_weights should be (%d,3,%d,%d,%d)', obj.n_basis, obj.n_k2, obj.n_k3, T);

    %% compute convective acceleration in physical space
    % transform to physical space
    Phi0        = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (basis splines) on grid
    Phi1        = obj.splinebasis(obj.x1vec, 1); % first derivative of basis splines on grid
    Phi2        = obj.splinebasis(obj.x1vec, 2); % second derivative of basis splines on grid
    u_phys      = ifft(ifft(conj(u_weights),[],4),[],3,'symmetric'); % n_spline,3,n_k2,n_k3,T
    u_phys      = pagemtimes(full(Phi0), u_phys); % n_x1,3,n_k2,n_k3,T
    % compute convective acceleration
    %   u_j * du_i/dx_j
    Dx1_operator= full(Phi1 * inv(Phi0));
    Dx2_operator= reshape(1i * obj.k2vec, [1,1,obj.n_k2,1]);
    Dx3_operator= reshape(1i * obj.k3vec, [1,1,1,obj.n_k3]);
    ugradu_phys = u_phys(:,1,:,:,:) .* pagemtimes(Dx1_operator, u_phys);
    ugradu_phys = ugradu_phys ...
        + u_phys(:,2,:,:,:) .* ifft(Dx2_operator .* fft(u_phys, [], 3), [], 3, 'symmetric');
    ugradu_phys = ugradu_phys ...
        + u_phys(:,3,:,:,:) .* ifft(Dx3_operator .* fft(u_phys, [], 4), [], 4, 'symmetric');

    %% compute Laplacian term
    Dxx_operator= full(Phi2 * inv(Phi0)); % second derivative operator in x1 direction
    Dyy_operator= reshape(-obj.k2vec.^2, [1,1,obj.n_k2,1]); % second derivative operator in x2 direction
    Dzz_operator= reshape(-obj.k3vec.^2, [1,1,1,obj.n_k3]); % second derivative operator in x3 direction
    % accumulate Laplacian terms
    lap_u_phys  = pagemtimes(Dxx_operator, u_phys); % n_spline,3,n_k2,n_k3,T
    lap_u_phys  = lap_u_phys + ifft(Dyy_operator .* fft(u_phys, [], 3), [], 3, 'symmetric'); % n_spline,3,n_k2,n_k3,T
    lap_u_phys  = lap_u_phys + ifft(Dzz_operator .* fft(u_phys, [], 4), [], 4, 'symmetric'); % n_spline,3,n_k2,n_k3,T
    %clear u_phys;

    %% solve for the pressure term using Lagrange multipliers
    % the pressure term acts to ensure  div(du/dt) = 0
    % we can enforce this by formulating the pressure field as a lagrange multiplier
    %
    % this is the principle of minimum pressure gradient
    % see Taha (2023) A minimization principle for incompressible fluid mechanics
    % Phys. Fluids 35, 127110 (2023); doi: 10.1063/5.0175959
    % Equation (10) states that the solution of the pressure field
    %   -grad(p) = v + u.grad(u) - nu*del2(u)
    % where 
    %   v = du/dt
    % is the Eulerian time derivative of the velocity field
    % is obtained by minimising
    %   A = || v + u.grad(u) - nu*del2(u) ||_2^2
    % subject to the constraint that
    %   div(v) = 0
    %
    % in other words, we seek the field v satisfying div(v) = 0 which
    % minimises
    %   || v - v0 ||_2^2
    % where v0 = -u.grad(u) + nu*del2(u)
    %
    % we solve this in Spline/Fourier space, where the constraint div(v)=0
    % is obtained from obj.constrainedKernel
    [~,P_constraint] = obj.constrainedKernel('Solenoidal', true); 
    % P_constraint is (M,3*n_spline,n_k2,n_k3)
    P_constraint=conj(P_constraint);% hack?
    
    % check definition of boundary condition
    %u_weights  = reshape(u_weights, 3*obj.n_basis, 1, obj.n_k2, obj.n_k3);
    %fprintf('field satisfies continuity to %g\n', norm(pagemtimes(P_constraint,u_weights), 'fro'));
    %div_u = pagemtimes(Dx1_operator, u_phys(:,1,:,:,:)) ...
    %  + ifft(Dx2_operator .* fft(u_phys(:,2,:,:,:), [], 3), [], 3, 'symmetric') ...
    %  + ifft(Dx3_operator .* fft(u_phys(:,3,:,:,:), [], 4), [], 4, 'symmetric');
    %fprintf('max |div u| = %g\n', max(abs(div_u(:))));

    % start with unconstrained, optimal solution for v = -u.grad(u) + nu*del2(u)
    Phi0_inv    = full(inv(Phi0));
    v_weights   = pagemtimes(Phi0_inv, -ugradu_phys  + obj.nu * lap_u_phys); % n_spline,3,n_k2,n_k3,T
    v_weights   = conj(fft(fft(v_weights,[],4),[],3)); % n_spline,3,n_k2,n_k3,T
    v_weights   = permute(v_weights, [1 2 5 3 4]); % (n_spline,3,T,n_k2,n_k3)
    v_weights   = reshape(v_weights, obj.n_basis*3, T, obj.n_k2, obj.n_k3); % (3*n_spline,T,n_k2,n_k3)

    % in weight space, the constraint is
    % P_proj(:,:,ik2,ik3) * v_weights(:,:,ik2,ik3) = 0
    % we solve this using the projection under the quadratic norm
    %  \int_a^b f(x)^2 dx
    % where f(x) = Phi(x)*a_weights_residual
    n_fine = 21; % number of fine points per grid cell
    G      = 0; % Gram matrix for inner product
    for ix1 = 1 : length(obj.x1vec)-1
        % construct Gram matrix for this x1 slice
        % integrate Phi(x1)'*Phi(x1) over the interval [x1vec(ix1), x1vec(ix1+1)]
        x1fine  = linspace(obj.x1vec(ix1), obj.x1vec(ix1+1), n_fine);
        Phi_fine= obj.splinebasis(x1fine, 0); % n_fine,n_spline
        dx1     = x1fine(2) - x1fine(1);
        % integrate using trapezoidal rule
        D       = dx1 * diag([.5 ones(1,n_fine-2) .5]); % trapezoidal rule weights
        G       = G + Phi_fine' * D * Phi_fine;
    end
    % create block matrix corresponding to each velocity component
    G           = blkdiag(G,G,G);

    % solve for pressure term at each (k2,k3) mode
    G_inv       = full(inv(G));
    PGP         = pagemtimes(P_constraint, pagemtimes(G_inv, 'none', P_constraint, 'ctranspose'));
    v_correction= pagemtimes(P_constraint, v_weights); % (M,T,n_k2,n_k3)
    v_correction= pagemldivide(PGP, v_correction); % (M,T,n_k2,n_k3)
    v_correction= pagemtimes(P_constraint, 'ctranspose', v_correction, 'none'); % (3*n_spline,T,n_k2,n_k3)
    v_correction= pagemtimes(G_inv, v_correction); % (3*n_spline,T,n_k2,n_k3)
    % fix rank issue with zero mode
    P0          = P_constraint(:,:,1);
    PGP0        = P0*G_inv*P0';
    v_correction(:,:,1) = G \ (P0'*pinv(PGP0)*P0*v_weights(:,:,1));
    % apply correction
    v_weights   = v_weights - v_correction; % (3*n_spline,T,n_k2,n_k3)
    % check that constraint is satisfied
    %div_v       = pagemtimes(P_constraint, v_weights); % (M,T,n_k2,n_k3)
    %fprintf('divergence constraint is satisfied to %g\n', max(abs(div_v), [], 'all') );
    % reshape back to (n_spline,3,n_k2,n_k3,T)
    v_weights   = reshape(v_weights, obj.n_basis, 3, T, obj.n_k2, obj.n_k3);
    v_weights   = permute(v_weights, [1 2 4 5 3]); % (n_spline,3,n_k2,n_k3,T)

    %fprintf('min(eig(PGP)) is %g\n', min(abs(pageeig(PGP)),[],'all'))

    % check that the residual is orthogonal to the feasible direction
    %res = pagemtimes(G, v_correction);
    %res = pagemtimes(Q_constraint, 'ctranspose', res, 'none');
    %fprintf('residual in orthogonal direction: %g\n', ...
    %    max(pagenorm(res),[],'all'));
    
    %% find a(x) = du/dt + u.grad(u)
    % solve for u.grad(u) weights based on ac_phys
    a_weights   = pagemtimes(Phi0_inv, ugradu_phys); % n_spline,3,n_k2,n_k3,T
    a_weights   = conj(fft(fft(a_weights,[],4),[],3)); % n_spline,3,n_k2,n_k3,T
    % add du/dt term
    a_weights   = a_weights + v_weights;
end