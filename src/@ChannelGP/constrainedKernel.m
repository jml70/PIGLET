function Q_proj = constrainedKernel(obj, Solenoidal, NoSlipBC)
    % constrainedKernel(Solenoidal, NoSlipBC)
    %
    % construct a set of projection matrices Q_k such that
    %   R_k     = Q_k * L_k * L_k' * Q_k'
    % describes the constrained Fourier/spline kernel coefficients
    % satisfying the solenoidal and/or no slip constraints,
    % where L_k is the unconstrained Cholesky factor of the kernel
    %
    % Input:
    %   Solenoidal  (1,1)   flag whether to apply solenoidal constraint
    %   NoSlipBC    (1,1)   flag whether to apply no slip constraint at obj.xwall
    % Output:
    %   Q_proj      (3*n_spline,N,n_k2,n_k3) array of 
    arguments
        obj         (1,1)   ChannelGP
        Solenoidal  (1,1)   logical = obj.Solenoidal
        NoSlipBC    (1,1)   logical = obj.NoSlipBC
    end

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    B1x1_grid       = obj.splinebasis(obj.x1vec, 1); % first derivative at grid points
    B0x1_wall       = obj.splinebasis(obj.xwall, 0); % zeroth derivative at wall

    % integrate over knot points to formulate continuity constraint
    B1_int          = B0x1_grid(2:end,:) - B0x1_grid(1:end-1,:);
    B0_int          = zeros(obj.n_x(1)-1, obj.n_basis);
    for m = 1 : obj.n_x(1)-1
        xfine       = linspace(obj.x1vec(m), obj.x1vec(m+1), 21);
        Bfine       = obj.splinebasis(xfine, 0);
        B0_int(m,:) = trapz(xfine, Bfine, 1);
    end
    % full spline basis
    Phi             = blkdiag(B0x1_grid, B0x1_grid, B0x1_grid);
    
    %% no slip constraint constraint at wall
    P_wall          = blkdiag(B0x1_wall, B0x1_wall, B0x1_wall);
    
    %% continuity constraint    
    Q_proj          = cell(1, 1, obj.n_k2, obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            %% define linear constraint upon spline coefficients
            % solenoidal property ensures coefficients satisfy
            % alpha_ij (B_j'(x) + 1i*k2*B_j(x) + 1i*k3*B_j(x)) = 0
            P_solenoidal    = [B1_int, 1i*obj.k2vec(ik2)*B0_int, 1i*obj.k3vec(ik3)*B0_int];
            % apply additional solenoidal constraint at wall
            P_solenoidal_w  = [B1x1_grid([1 end],:), 1i*obj.k2vec(ik2)*B0x1_grid([1 end],:), 1i*obj.k3vec(ik3)*B0x1_grid([1 end],:)];
            %P_solenoidal    = [B1x1_grid, 1i*obj.k2vec(ik2)*B0x1_grid, 1i*obj.k3vec(ik3)*B0x1_grid];
            
            % collect boundary conditions
            P_linear        = [];
            if NoSlipBC
                P_linear    = P_wall;
            end
            if Solenoidal
                P_linear    = [P_linear; P_solenoidal; P_solenoidal_w];
            end
            P_linear        = P_linear.';

            %% skip if no boundary conditions
            if isempty(P_linear)
                Q_proj{1,1,ik2,ik3} = eye(3*obj.n_basis);
                continue;
            end

            %% create orthogonal basis for solution on weighted regular grid
            [U,sigma,~]     = svd(full(P_linear));
            % check for linear independence of constraints
            %sigma           = diag(sigma);
            n_constraint    = size(P_linear,2);%find(sigma > eps(sigma(1)), 1, 'last');
            P_null          = U(:,(n_constraint+1):end);
            Q_proj{1,1,ik2,ik3} = P_null;
        end
    end
    Q_proj          = cell2mat(Q_proj);
end
