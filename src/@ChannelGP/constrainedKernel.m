function [Q_proj,P_constraint] = constrainedKernel(obj, options)
    % constrainedKernel(Solenoidal, NoSlipBC)
    %
    % construct a set of projection matrices Q_k such that
    %   R_k     = Q_k * L_k * L_k' * Q_k'
    % describes the constrained Fourier/spline kernel coefficients
    % satisfying the solenoidal and/or no slip constraints,
    % where L_k is the unconstrained Cholesky factor of the kernel
    %
    % Optional Input Arguments:
    %   Solenoidal  (1,1)   flag whether to apply solenoidal constraint
    %   NoSlipBC    (1,1)   flag whether to apply no slip constraint at obj.xwall
    %   PeriodicBC  (1,1)   flag whether to apply periodic boundary condition 
    % Output:
    %   Q_proj      (3*n_spline,N,n_k2,n_k3) array of vectors spanning the null space of the constraints
    %   P_proj      (3*n_spline,M,n_k2,n_k3) array of vectors spanning the row space of the constraints
    %
    arguments
        obj         (1,1)   ChannelGP
        options.Solenoidal  (1,1)   logical = obj.Solenoidal
        options.NoSlipBC    (1,1)   logical = obj.NoSlipBC
        options.PeriodicBC  (1,1)   logical = obj.PeriodicBC
    end

    assert(~(options.NoSlipBC && options.PeriodicBC), ...
        'Periodic boundary condition is incompatible with no slip boundary condition. Set only one of PeriodicBC or NoSlipBC');

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    B1x1_grid       = obj.splinebasis(obj.x1vec, 1); % first derivative at grid points
    B2x1_grid       = obj.splinebasis(obj.x1vec, 2); % second derivative at grid points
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

    %% periodic boundary condition
    P_periodic      = [(B0x1_grid(end,:) - B0x1_grid(1,:));% continuity at edges
                       (B1x1_grid(end,:) - B1x1_grid(1,:));% continuity of first derivative at edges
                       (B2x1_grid(end,:) - B2x1_grid(1,:))];% continuity of second derivative at edges
    P_periodic      = blkdiag(P_periodic, P_periodic, P_periodic);
    
    %% continuity constraint    
    Q_proj          = cell(1, 1, obj.n_k2, obj.n_k3);
    P_constraint    = cell(1, 1, obj.n_k2, obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            %% define linear constraint upon spline coefficients
            % collect boundary conditions
            P        = [];
            if options.NoSlipBC
                P    = P_wall;
            end
            if options.PeriodicBC
                P    = P_periodic;
            end

            if options.Solenoidal
                % solenoidal property ensures coefficients satisfy
                % alpha_ij (B_j'(x) + 1i*k2*B_j(x) + 1i*k3*B_j(x)) = 0
                
                % conservation form of continuity equation
                % writes integral form of continuity equation for a set of cells
                % defined by the mesh obj.x1vec
                %P_solenoidal    = [B1_int, 1i*obj.k2vec(ik2)*B0_int, 1i*obj.k3vec(ik3)*B0_int];
                % no additional solenoidal constraint at wall
                P_solenoidal_w = [];
                
                % point-wise definition of continuity equation
                % formulates PDE for continuity at a set of control points
                % defined on the grid obj.x1vec
                P_solenoidal    = [B1x1_grid, 1i*obj.k2vec(ik2)*B0x1_grid, 1i*obj.k3vec(ik3)*B0x1_grid];
                %P_solenoidal_w  = [B1x1_grid([1 end],:), 1i*obj.k2vec(ik2)*B0x1_grid([1 end],:), 1i*obj.k3vec(ik3)*B0x1_grid([1 end],:)];
                %warning('point-wise continuity definition')

                P    = [P; P_solenoidal; P_solenoidal_w];
            end

            %% skip if no boundary conditions
            if isempty(P)
                Q_proj{1,1,ik2,ik3} = eye(3*obj.n_basis);
                P_constraint{1,1,ik2,ik3} = zeros(0, 3*obj.n_basis);
                continue;
            end

            %% create orthogonal basis for solution on weighted regular grid
            [U,sigma,~]     = svd(full(P.'));
            % check for linear independence of constraints
            %sigma           = diag(sigma);
            n_constraint    = size(P,1);%find(sigma > eps(sigma(1)), 1, 'last');
            % null-space of P operator forms orthogonal set of unit vectors
            % that the solution may span
            P_null          = U(:,(n_constraint+1):end); 
            Q_proj{1,1,ik2,ik3} = P_null;
            P_constraint{1,1,ik2,ik3} = full(P);%
        end
    end
    Q_proj          = cell2mat(Q_proj);
    P_constraint    = cell2mat(P_constraint);
end
