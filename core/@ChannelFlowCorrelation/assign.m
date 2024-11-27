function assign(obj, Rij, Ubar, m, n)
    % assign(Rij, m, n)
    % 
    % assign two-point correlation function to specified data
    % Input:
    %   Rij         (n_x1p,n_x1,n_x2,n_x3,3,3) 
    %       two point correlation tensor
    %   Ubar        (3,n_x1p)   mean velocity profile in wall normal (x1) direction
    %   m           (1,1)       index of first timestep
    %   n           (1,1)       index of second timestep
    arguments
        obj         (1,1)           ChannelFlowCorrelation
        Rij         (:,:,:,:,3,3)   double
        Ubar        (3,:)           double
        m           (1,1)           double {mustBePositive,mustBeInteger} = 1
        n           (1,1)           double {mustBePositive,mustBeInteger} = 1
    end
    assert(all(size(Rij, 1:4) == obj.n_x), 'correlation tensor field must be of size (%d,%d,%d,%d,3,3)', obj.n_x(1), obj.n_x(2), obj.n_x(3), obj.n_x(4));
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    assert(size(Ubar,2) == obj.n_x(1), 'mean velocity profile should be (3,%d) array', obj.n_x(1));
    icorrel             = obj.pairmap(m, n);

    %% solve for spline coefficients
    % B * alpha(:,k) = Rij(:,k) for all k = 1 : n_k
    % solve along first dimension x1', B''(x1(1))=0, B''(x1(end)) = 0
    B0_x1               = obj.splinebasis([1;0;0;0] * obj.x1vec);
    B0_x1               = B0_x1{1};
    B2_x1               = obj.splinebasis([1;0;0;0] * obj.x1vec([1 end]), [2 0 0 0]);
    B2_x1               = B2_x1{1};
    alpha_mn            = padarray(Rij, [2 0 0 0 0 0], 0, 'post');
    alpha_mn            = mldividen([B0_x1; B2_x1], alpha_mn, 1);

    % solve along second dimension x1, subject to B1''(x1([1 end]))=0
    alpha_mn            = padarray(alpha_mn, [0 2 0 0 0 0], 0, 'post');
    alpha_mn            = mldividen([B0_x1; B2_x1], alpha_mn, 2);

    % solve along third dimension x2, subject to periodic BC
    B0_x2               = obj.splinebasis([0;0;1;0] * obj.x2vec);
    B0_x2               = B0_x2{3};
    B1_x2               = obj.splinebasis([0;0;1;0] * obj.x2vec([1 end]), [0 0 1 0]);
    B1_x2               = B1_x2{3};
    alpha_mn            = padarray(alpha_mn, [0 0 2 0 0 0], 0, 'post');
    alpha_mn            = mldividen([B0_x2; B1_x2], alpha_mn, 3);
    
    % solve along fourth dimension x3, subject to periodic BC 
    B0_x3               = obj.splinebasis([0;0;0;1] * obj.x3vec);
    B0_x3               = B0_x3{4};
    B1_x3               = obj.splinebasis([0;0;0;1] * obj.x3vec([1 end]), [0 0 0 1]);
    B1_x3               = B1_x3{4};
    alpha_mn            = padarray(alpha_mn, [0 0 0 2 0 0], 0, 'post');   
    alpha_mn            = mldividen([B0_x3; B1_x3], alpha_mn, 4);

    %% solve for spline coefficients of mean velocity profile
    % basis is defined on [x1;wall], so have to concatenate zeros
    % to boundary condition
    B0_x1               = obj.splinebasis([1;0;0;0] * obj.x1vec);
    B1_x1               = obj.splinebasis([1;0;0;0] * obj.x1vec(1  ), [1 0 0 0]);
    B2_x1               = obj.splinebasis([1;0;0;0] * obj.x1vec(end), [2 0 0 0]);
    basis               = full([B0_x1{1}; B1_x1{1}; B2_x1{1}]);
    alpha_Ubar          = pinv(basis)*[Ubar'; zeros(2,3)];
    
    %% solve spline coefficients for Reynolds stress profile
    n_x1                = size(Rij,1);
    uiuj_var            = zeros(n_x1,3,3);
    ix2                 = find(obj.x2vec==0);
    ix3                 = find(obj.x3vec==0);
    for n = 1 : n_x1
        uiuj_var(n,:,:) = shiftdim(Rij(n,n,ix2,ix3,:,:), 3);
    end
    alpha_uu            = pinv(basis)*[uiuj_var(:,:); zeros(2,9)];
    alpha_uu            = reshape(alpha_uu, [obj.n_basis(1) 3 3]);

    %% store
    n_alpha             = prod(obj.n_basis);
    alpha_mn            = reshape(alpha_mn, [n_alpha 9]);
    obj.alphaR(:,:,icorrel)   = alpha_mn;
    obj.alphaU          = alpha_Ubar;
    obj.alphaUU         = alpha_uu;
end