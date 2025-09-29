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
        obj     (1,1) ChannelGP
        x       (3,:) double
    end
    P           = size(x, 2);

    %% evaluate spline basis functions
    Phi1        = obj.splinebasis(x(1,:),0); % P x n_spline
    
    %% evaluate inverse transform at r2=0 and r3=0
    kernel      = obj.kernel(); % n_spline*3 x n_spline*3 x n_k2 x n_k3
    R00_spl     = mean(real(kernel), [3 4]);
    R00_spl     = reshape(R00_spl, [obj.n_basis 3 obj.n_basis 3]); % n_spline x 3 x n_spline x 3

    %% evaluate inner product with basis functions
    R11_phys    = squeeze(R00_spl(:,1,:,1)); % n_spline x n_spline
    R22_phys    = squeeze(R00_spl(:,2,:,2)); 
    R33_phys    = squeeze(R00_spl(:,3,:,3));
    u1_var      = dot(Phi1 * R11_phys, Phi1, 2); % P x 1
    u2_var      = dot(Phi1 * R22_phys, Phi1, 2);
    u3_var      = dot(Phi1 * R33_phys, Phi1, 2);
    u_var       = [u1_var u2_var u3_var]'; % 3 x P
end
