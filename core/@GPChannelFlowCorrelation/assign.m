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
        obj         (1,1)           GPChannelFlowCorrelation
        Rij         (:,:,:,:,3,3)   double
        Ubar        (3,:)           double
        m           (1,1)           double {mustBePositive,mustBeInteger} = 1
        n           (1,1)           double {mustBePositive,mustBeInteger} = 1
    end
    assert(all(size(Rij, 1:4) == obj.n_r([1 1 2 3])), 'correlation tensor field must be of size (%d,%d,%d,%d,3,3)', obj.n_x([1 1 2 3]));
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    assert(size(Ubar,2) == obj.n_x(1), 'mean velocity profile should be (3,%d) array', obj.n_x(1));
    icorrel             = obj.pairmap(m, n);

    %% permute ordering to x1,:,x1',:,r2,r3
    Rij                 = permute(Rij, [1 5 2 6 3 4]);
    % size should be n_x1, 3, n_x1, 3, n_k2, n_k3

    %% solve for spline coefficients
    % B * alpha(:,k) = Rij(:,k) for all k = 1 : n_k
    % solve along first dimension x1', B''(x1(1))=0, B''(x1(end)) = 0
    B0_x1               = obj.splinebasis(obj.x1vec, 0);% zeroth derivative at grid points
    B1_x1               = obj.splinebasis(obj.x1vec, 1);% first derivative at grid points
    B2_x1               = obj.splinebasis(obj.x1vec, 2);% second derivative at grid points
    Rij_spcoefs         = padarray(Rij, [2 0 0 0 0 0], 0, 'post');
    basis               = full([B0_x1; B2_x1([1 end],:)]);
    Rij_spcoefs         = mldividen(basis, Rij_spcoefs, 1);% x1 dimension

    % solve along second dimension x1, subject to B1''(x1([1 end]))=0
    Rij_spcoefs         = padarray(Rij_spcoefs, [0 0 2 0 0 0], 0, 'post');
    Rij_spcoefs         = mldividen(basis, Rij_spcoefs, 3);% x1' dimension

    % Fourier transform
    Rij_spcoefs         = ifftshift(Rij_spcoefs, 6);% shift origin so r3=0 corresponds to first element
    Rij_spcoefs         = ifftshift(Rij_spcoefs, 5);% shift origin so r2=0 corresponds to first element
    obj.Rij_four        = fft(fft(Rij_spcoefs, [], 6), [], 5);

    %% solve for spline coefficients of mean velocity profile
    % basis is defined on [x1;wall], so have to concatenate zeros
    % to boundary condition
    % zero first  derivative at x=0 on centreline
    % zero second derivative at x=-H
    basis               = full([B0_x1; B1_x1(end,:); B2_x1(1  ,:)]);
    alpha_Ubar          = pinv(basis)*[Ubar'; zeros(2,3)];
    
    %% solve spline coefficients for Reynolds stress profile
    n_x1                = size(Rij,1);
    uiuj_var            = zeros(n_x1,3,3);
    ir2origin           = obj.r2vec==0;
    ir3origin           = obj.r3vec==0;
    for n = 1 : n_x1
        uiuj_var(n,:,:) = squeeze(Rij(n,:,n,:,ir2origin,ir3origin));
    end
    alpha_uu            = pinv(basis)*[uiuj_var(:,:); zeros(2,9)];
    alpha_uu            = reshape(alpha_uu, [obj.n_basis(1) 3 3]);

    %% store spline coefficients
    obj.alphaU          = alpha_Ubar;
    obj.alphaUU         = alpha_uu;
end