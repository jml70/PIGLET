function setHyperparameters(obj, R_phys, Ubar)
    % setHyperparameters(R_phys, Ubar)
    % 
    % assign kernel hyperparameters from ground truth definition
    % of two-point correlation tensor and mean velocity profile
    %
    % the mean velocity profile is defined on a Cartesian grid 
    % in the wall normal direction given by obj.x1vec
    %
    % the two-point correlation tensor is defined on a grid in (x1,x1',r2,r3)
    % defined by obj.x1vec, obj.r2vec and obj.r3vec
    %
    % Input:
    %   R_phys     (n_x1p,n_x1,n_x2,n_x3,3,3) 
    %               two point correlation tensor
    %   Ubar        (3,n_x1p)   mean velocity profile in wall normal (x1) direction
    arguments
        obj         (1,1)           ChannelGP
        R_phys      (:,:,:,:,3,3)   double
        Ubar        (3,:)           double
    end
    R_size = [obj.n_x(1) obj.n_x(1) obj.n_r(2) obj.n_r(3) 3 3];
    assert(isequal(size(R_phys), R_size), 'correlation tensor field must be of size (%d,%d,%d,%d,%d,%d)', R_size);

    %% permute ordering to x1,:,x1',:,r2,r3
    R_phys                 = permute(R_phys, [1 5 2 6 3 4]);
    % size should be n_x1, 3, n_x1, 3, obj.n_k2, obj.n_k3

    %% solve for spline coefficients
    Phi1                = obj.splinebasis(obj.x1vec, 0);% zeroth derivative at grid points
    Phi1_block          = blkdiag(Phi1,Phi1,Phi1);
    % reshape to (n_basis*3, n_basis*3, obj.n_k2, obj.n_k3)
    Phi1_inv            = full(inv(Phi1_block));
    R_phys_spcoefs      = reshape(R_phys, [obj.n_basis(1)*3, obj.n_basis(1)*3, obj.n_k2, obj.n_k3]);
    R_phys_spcoefs      = pagemtimes(Phi1_inv, pagemtimes(R_phys_spcoefs, Phi1_inv'));

    %% Fourier transform
    R_phys_spcoefs      = ifftshift(R_phys_spcoefs, 4);% shift origin so r3=0 corresponds to first element
    R_phys_spcoefs      = ifftshift(R_phys_spcoefs, 3);% shift origin so r2=0 corresponds to first element
    R_four_spcoefs      = fft(fft(R_phys_spcoefs, [], 4), [], 3);


    %% compute factorisation of kernel
    kernelFactor    = cell(1,1,obj.n_k2,obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            % extract block
            Rk          = R_four_spcoefs(:,:,ik2,ik3);
            % ensure symmetry
            Rk          = 0.5 * (Rk + Rk');
            % project to positive semi-definite
            Rk          = projectPSD(Rk);
            % compute Cholesky factorisation
            [Lk,p] = chol(Rk, 'lower');
            while p ~= 0
                % add small nugget until factorisation succeeds
                lambda  = norm(Rk) * 1e-10;
                Rk      = Rk + lambda*eye(size(Rk));
                [Lk,p]  = chol(Rk, 'lower');
            end
            % store factor
            kernelFactor{1,1,ik2,ik3} = Lk;
        end
    end
    obj.kernelFactor = cell2mat(kernelFactor);

    %% solve for spline coefficients of mean velocity profile
    alpha_Ubar          = Phi1\Ubar';
    
    %% solve spline coefficients for Reynolds stress profile
    n_x1                = size(R_phys,1);
    uiuj_var            = zeros(n_x1,3,3);
    ir2origin           = obj.r2vec==0;
    ir3origin           = obj.r3vec==0;
    for n = 1 : n_x1
        uiuj_var(n,:,:) = squeeze(R_phys(n,:,n,:,ir2origin,ir3origin));
    end
    alpha_uu            = Phi1\uiuj_var(:,:);
    alpha_uu            = reshape(alpha_uu, [obj.n_basis(1) 3 3]);

    %% store spline coefficients
    obj.alphaU          = alpha_Ubar;
    obj.alphaUU         = alpha_uu;

    %% solve for mean weights
    obj.meanWeight      = zeros(obj.n_basis(1), 3, obj.n_k2, obj.n_k3);
    obj.meanWeight(:,:,1,1) = obj.alphaU * obj.n_k2 * obj.n_k3;% account for FFT normalisation
end