function u_var = variance(obj, x)
    % variance(x)
    % 
    % Evaluate the single-point variance R(x, x) 
    %
    % Input:
    %   x       (3,P)   3D spatial coordinates of P points 
    % Output:
    %   R       (3,P)   variance of velocity at each x
    arguments
        obj     (1,1) TwoPointTwoTimeCorrelation
        x       (3,:) double
    end
    P           = size(x, 2);

    %% evaluate spline basis functions
    B0_m        = obj.splinebasis(x(1,:),0); % P x n_spline
    
    %% evaluate inverse transform at r2=0 and r3=0
    Rij_spl_r0  = mean(real(obj.Rij_four), [5 6]);

    %% evaluate inner product with basis functions
    R11_phys    = squeeze(Rij_spl_r0(:,1,:,1)); % n_spline x n_spline
    R22_phys    = squeeze(Rij_spl_r0(:,2,:,2)); 
    R33_phys    = squeeze(Rij_spl_r0(:,3,:,3));
    u1_var      = dot(B0_m * R11_phys, B0_m, 2); % P x 1
    u2_var      = dot(B0_m * R22_phys, B0_m, 2);
    u3_var      = dot(B0_m * R33_phys, B0_m, 2);
    u_var       = [u1_var u2_var u3_var]'; % 3 x P
end
