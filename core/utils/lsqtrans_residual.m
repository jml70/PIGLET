function [resnorm, gradient] = lsqtrans_residual(G_flat, R_four, Y_phys, rho_phys)
    % [res, gradient] = lsqtrans_residual(G_four, R_four, Y_phys, rho_phys)
    %
    % evaluate the sum of squares residual and gradient of the objective
    % function
    %
    %   J = |rho_phys .* (Y_phys - ifft(ifft(pagemtimes(R_four,G_four)))|
    %
    arguments
        G_flat  (:,1)
        R_four  (:,:,:,:)
        Y_phys  (:,:,:,:)
        rho_phys (:,:)
    end
    M           = size(R_four, 1);
    assert(size(R_four,2) == M, 'first two dimensions of R_four should be same size')
    P           = size(R_four, 3);
    Q           = size(R_four, 4);
    assert(isequal(size(R_four), size(Y_phys)), 'R_four should be same size as Y_phys')
    assert(size(rho_phys,1)==P && size(rho_phys,2)==Q, 'rho_phys should be P x Q')
    rho_phys    = shiftdim(rho_phys,-2); % reshape to 1,1,P,Q

    %% decode parametrisation of model G
    % reshape to page array format
    G_four      = reshape(G_flat, [M M P Q]);
    % identify complex conjugate pairs
    p_prime     = [1 P:-1:2];   % complex conjugate pair of p=1:P
    q_prime     = [1 Q:-1:2];   % complex conjugate pair of q=1:Q
    % enforce conjugate symmetry of transfer function matrix G
    G_four      =   (G_four + G_four(:,:,p_prime, q_prime))/2 ...
                +1i*(G_four - G_four(:,:,p_prime, q_prime))/2;
    clear G_flat;

    %% compute residual
    C_four      = pagemtimes(R_four, G_four);
    clear G_four;
    C_phys      = ifft(ifft(C_four, [], 4), [], 3, 'symmetric');
    clear C_four;
    Delta_phys  = C_phys .* rho_phys - Y_phys;
    clear C_phys;
    resnorm     = sum(Delta_phys.^2, 'all');
    if nargout < 2
        return;
    end

    %% compute gradient with respect to fourier coefficients in G
    % weight residual in physical space
    Delta_phys  = rho_phys .* Delta_phys;
    % obtain Fourier transform
    % account for normalisation
    Delta_four  = fft(fft(Delta_phys,[],3),[],4) / (P*Q);
    clear Delta_phys;
    % apply transformation in Fourier space
    gradient    = 2*pagemtimes(R_four, 'ctranspose', Delta_four, 'none');
    clear Delta_four;
    
    %% map to symmetry pairs
    gradient    =  1/2*(gradient + gradient(:, :, p_prime, q_prime)) ...
                - 1i/2*(gradient - gradient(:, :, p_prime, q_prime));
    % real part should be zero
    gradient    = real(gradient(:));
end