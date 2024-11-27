function Rij_phys = initialiseCovariance(obj, sigma, Solenoidal, NoSlip)
    % initialiseCovariance
    %
    % initialise two-point covariance model with a set of Gaussian blobs 
    % corresponding to a set of features like
    %   u_i(x)    = A_i exp( -1/2 * (x-x0)' * diag(sigma.^2) * (x-x0) )
    %
    % with uncorrel
    %
    arguments
        obj         (1,1) GPChannelFlowCorrelation
        sigma       (1,3) % width of Gaussian kernel
        Solenoidal  (1,1) logical = true % apply solenoidal constraint
        NoSlip      (1,1) logical = true % apply no slip constraint
    end
    n_spline    = obj.n_basis(1);

    %% create Gaussian basis functions
    [x1m,x1p,r2m,r3m] = ndgrid(obj.x1vec, obj.x1vec, obj.r2vec, obj.r3vec);
    Phi         = exp(-1/2*((x1p-x1m).^2/sigma(1)^2 + r2m.^2/sigma(2)^2 + r3m.^2/sigma(3)^2));

    %% solve for Gaussian RBF coefficients
    fprintf('creating Gaussian blob correlation...\n');
    Phi_r0      = Phi(:,:,obj.r2vec==0,obj.r3vec==0);
    uiuj_profile= obj.reynoldsStress([1;0;0]*obj.x1vec);
    alpha       = lsqminnorm(Phi_r0.^2, [uiuj_profile(:,1,1), uiuj_profile(:,2,2), uiuj_profile(:,3,3)]);
    
    %% evaluate correlation function
    Rij_phys    = zeros(n_spline, 3, n_spline, 3, obj.n_k2, obj.n_k3);
    for c = 1 : 3
        Rcc     = pagemtimes(Phi, pagemtimes(diag(alpha(:,c)), 'none', Phi, 'transpose'));
        Rij_phys(:,c,:,c,:,:) = reshape(Rcc,n_spline,1,n_spline,1,obj.n_k2,obj.n_k3);
        
        %% debug plot
        continue;
        figure(90);
        clf;
        plot(obj.x1vec,diag(Rcc(:,:,obj.r2vec==0,obj.r3vec==0)),'o-')
        hold on;
        plot(obj.x1vec,uiuj_profile(:,c,c),'.-');
    end
    Rij_four    = fftshift(fftshift(Rij_phys,6),5);% shift so that origin is at (1,1)
    Rij_four    = fft(fft(Rij_four,[],5),[],6);
    Rij_four    = reshape(Rij_four, [n_spline*3, n_spline*3, obj.n_k2, obj.n_k3]);

    %% find projection matrices
    fprintf('building constraint...\n');
    Q_proj      = obj.constrainedKernel(Solenoidal,NoSlip);
    
    %% project onto nearest solution that satisfies constraints
    fprintf('projecting onto constraints...\n');
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            % solve for R_k = Q_k * J * Q_k' in a way that minimises
            % residual
            R_k     = Rij_four(:,:,ik2,ik3);
            Q_k     = Q_proj(:,:,ik2,ik3);
            Q_k_inv = pinv(Q_k);
            J_k     = Q_k_inv * R_k * Q_k_inv';
            J_k     = projectPSD(J_k);
            Rij_four(:,:,ik2,ik3) = Q_k * J_k * Q_k';
        end
    end

    %% convert back to physical space
    Rij_phys    = ifft(ifft(Rij_four,[],3),[],4,'symmetric');
    Rij_phys    = ifftshift(ifftshift(Rij_phys,4),3);
    Rij_phys    = reshape(Rij_phys, n_spline, 3, n_spline, 3, obj.n_k2, obj.n_k3);

    %% convert to spline coefficients
    B0_grid     = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    Phi         = blkdiag(B0_grid,B0_grid,B0_grid);
    Phi_inv     = full(inv(Phi));
    Rij_four    = pagemtimes(Phi_inv, pagemtimes(Rij_four, Phi_inv'));
    % reshape
    Rij_four    = reshape(Rij_four, n_spline, 3, n_spline, 3, obj.n_k2, obj.n_k3);
    obj.Rij_four= Rij_four;

end