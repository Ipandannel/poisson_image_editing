import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector
from scipy.sparse import lil_matrix, linalg
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

def select_file():
    """
    Opens a file dialog to select an image file.
    """
    root = Tk()
    root.withdraw() 
    root.attributes("-topmost", True)
    file_path = askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
    )
    root.destroy()
    return file_path
def get_unique_filename(directory, base_name, extension):
    """
    Generates a unique filename by appending an incrementing number to the base name.
    """
    i = 1
    while os.path.exists(os.path.join(directory, f"{base_name}({i}){extension}")):
        i += 1
    return os.path.join(directory, f"{base_name}({i}){extension}")
def select_region_greyscale(image_path):
    """
    Allows the user to select a polygonal region on a grayscale image.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found or could not be read.")
    fig, ax = plt.subplots()
    ax.imshow(img, cmap='gray')
    points = []
    def onselect(verts):
        nonlocal points
        points = verts
        plt.close()
    selector = PolygonSelector(ax, onselect)
    plt.title("Draw a polygon")
    plt.show()
    mask = np.zeros(img.shape, dtype=np.uint8)
    if points:
        cv2.fillPoly(mask, [np.array(points, np.int32)], 255)
    return img, mask


def select_region(image_path):
    """
    Allows the user to select a polygonal region on a color image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found or could not be read.")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots()
    ax.imshow(img_rgb)
    points = []
    def onselect(verts):
        nonlocal points
        points = verts
        plt.close()
    selector = PolygonSelector(ax, onselect)
    plt.title("Draw a polygon and press 'Enter'")
    plt.show()
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    if points:
        cv2.fillPoly(mask, [np.array(points, np.int32)], 255)
    return img, mask

def compute_gradient_field(log_img):
    """
    Computes the gradient field of the logarithm of the image.
    """
    grad_x = cv2.Sobel(log_img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(log_img, cv2.CV_64F, 0, 1, ksize=3)
    return grad_x, grad_y


def transform_gradient_field(grad_x, grad_y, mask, alpha, beta):
    """
    Applies the non-linear transformation to the gradient field.
    """
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    transformed_grad_x = np.zeros_like(grad_x)
    transformed_grad_y = np.zeros_like(grad_y)
    for y, x in zip(*np.where(mask == 255)):
        grad_norm = gradient_magnitude[y, x]
        if grad_norm > 0:
            scaling_factor = alpha * beta * (grad_norm**(-beta))
            transformed_grad_x[y, x] = scaling_factor * grad_x[y, x]
            transformed_grad_y[y, x] = scaling_factor * grad_y[y, x]
    return transformed_grad_x, transformed_grad_y


def poisson_solver_with_guidance(div_v, img, mask):
    """
    Solves the Poisson equation with the guidance field.
    """
    h, w = img.shape
    laplace = lil_matrix((h * w, h * w))
    b = div_v.flatten()
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if mask[y, x]:
                laplace[idx, idx] = 4
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if mask[ny, nx]:
                            laplace[idx, nidx] = -1
            else:
                laplace[idx, idx] = 1
    laplace = laplace.tocsr()
    solution = linalg.spsolve(laplace, b)
    return solution.reshape(h, w)

def laplace_solver(img, mask):
    """
    Solves the Laplace equation for the selected region in the image.
    """
    h, w = img.shape
    laplace = lil_matrix((h * w, h * w))
    b = np.zeros(h * w)
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if mask[y, x]:  # Inside the region
                laplace[idx, idx] = 4
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if mask[ny, nx]:
                            laplace[idx, nidx] = -1
                        else:
                            b[idx] += img[ny, nx]
            else:
                laplace[idx, idx] = 1
                b[idx] = img[y, x]
    laplace = laplace.tocsr()
    solution = linalg.spsolve(laplace, b)
    return solution.reshape(h, w)


def fill_region_with_interpolation(img, mask):
    """
    Fills the selected region using the Laplace solution.
    """
    interpolated = laplace_solver(img, mask)
    result = img.copy()
    result[mask == 255] = interpolated[mask == 255]
    return result

def compute_laplacian(img):
    """
    Computes the Laplacian of an image (∆g).
    """
    kernel = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]])
    return cv2.filter2D(img, -1, kernel)
def edge_detection(img, method="canny"):
    """
    Detects edges in the image and creates a binary mask.
    """
    if method == "canny":
        edges = cv2.Canny(img, 100, 200)
    elif method == "sobel":
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(grad_x**2 + grad_y**2)
        edges = (edges > edges.mean()).astype(np.uint8) * 255
    else:
        raise ValueError("Unknown edge detection method.")
    return edges


def texture_flattening(img, mask):
    """
    Applies texture flattening to a color image using a sparse sieve and Poisson editing.
    """
    h, w, _ = img.shape
    flattened_img = np.zeros_like(img, dtype=np.uint8)
    edge_mask = edge_detection(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), method="canny")
    refined_mask = cv2.bitwise_and(mask, edge_mask)
    for c in range(3):
        channel = img[:, :, c]
        laplace = lil_matrix((h * w, h * w))
        b = np.zeros(h * w)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if refined_mask[y, x]:
                    laplace[idx, idx] = 4
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            nidx = ny * w + nx
                            if refined_mask[ny, nx]:
                                laplace[idx, nidx] = -1
                                b[idx] += float(channel[ny, nx]) - float(channel[y, x])
                else: 
                    laplace[idx, idx] = 1
                    b[idx] = float(channel[y, x]) 
        laplace = laplace.tocsr()
        solution = linalg.spsolve(laplace, b)
        flattened_img[:, :, c] = np.clip(solution.reshape(h, w), 0, 255).astype(np.uint8)
    return flattened_img

def seamless_clone(source_img, target_img, mask, method="import"):
    """
    Performs seamless cloning for colour images by solving the Poisson equation.
    """
    if len(source_img.shape) == 2:
        source_img = source_img[:, :, np.newaxis]
        target_img = target_img[:, :, np.newaxis]
    result = np.zeros_like(target_img)
    source_img = source_img.astype(np.float32)
    target_img = target_img.astype(np.float32)
    for c in range(source_img.shape[2]):
        source_channel = source_img[:, :, c]
        target_channel = target_img[:, :, c]
        result[:, :, c] = seamless_clone_single_channel(
            source_channel, target_channel, mask, method)
    if result.shape[2] == 1:
        return result[:, :, 0]
    return result


def seamless_clone_single_channel(source_channel, target_channel, mask, method="import"):
    """
    Performs seamless cloning for a single channel by solving the Poisson equation.
    """
    h, w = target_channel.shape
    laplace = lil_matrix((h * w, h * w))
    b = np.zeros(h * w)
    laplacian_source = compute_laplacian(source_channel)
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if mask[y, x]:
                laplace[idx, idx] = 4
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if mask[ny, nx]:
                            laplace[idx, nidx] = -1
                        else:
                            b[idx] += target_channel[ny, nx]  
            else:
                laplace[idx, idx] = 1
                b[idx] = target_channel[y, x]
    for y in range(h):
        for x in range(w):
            if mask[y, x]: 
                idx = y * w + x
                if method == "import":
                    b[idx] += laplacian_source[y, x]  
                elif method == "mix":
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            source_grad = float(source_channel[ny, nx] - source_channel[y, x])
                            target_grad = float(target_channel[ny, nx] - target_channel[y, x])
                            b[idx] += (
                                source_grad
                                if abs(source_grad) > abs(target_grad)
                                else target_grad
                            )
    laplace = laplace.tocsr()
    solution = linalg.spsolve(laplace, b)
    cloned_region = np.clip(solution.reshape(h, w), 0, 255).astype(np.uint8)
    return cloned_region

def task1(output_dir):
    """
    Task 1: Region filling using the Laplace equation.
    """
    image_path = select_file()
    if not image_path:
        print("No image selected. Returning to menu.")
        return
    os.makedirs(output_dir, exist_ok=True)
    img, mask = select_region_greyscale(image_path)
    result = fill_region_with_interpolation(img, mask)
    filled_image_path = get_unique_filename(output_dir, "filled_img_task1", ".png")
    cv2.imwrite(filled_image_path, result)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(img, cmap='gray')
    plt.subplot(1, 3, 2)
    plt.title("Selected Region Mask")
    plt.imshow(mask, cmap='gray')
    plt.subplot(1, 3, 3)
    plt.title("Filled Image")
    plt.imshow(result, cmap='gray')
    plt.tight_layout()
    plt.show()
    print(f"Saved filled image as: {filled_image_path}")

def task2(output_dir):
    """
    Task 2: Seamless cloning for grayscale images with polygon preview during placement.
    """
    print("Select the source image:")
    source_path = select_file()
    if not source_path:
        print("No source image selected. Returning to menu.")
        return
    print("Select the target image:")
    target_path = select_file()
    if not target_path:
        print("No target image selected. Returning to menu.")
        return
    os.makedirs(output_dir, exist_ok=True)
    source_img = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
    target_img = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
    if source_img is None or target_img is None:
        print("One of the images could not be loaded. Returning to menu.")
        return
    _, mask = select_region_greyscale(source_path)
    mask = mask.astype(np.uint8)
    y_indices, x_indices = np.where(mask == 255)
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    selected_region = source_img[y_min:y_max + 1, x_min:x_max + 1]
    mask_region = mask[y_min:y_max + 1, x_min:x_max + 1]
    preview_img = target_img.copy()
    fig, ax = plt.subplots()
    def update_preview(x_offset, y_offset):
        preview_img_with_overlay = target_img.copy()
        y_start = max(0, y_offset - mask_region.shape[0] // 2)
        x_start = max(0, x_offset - mask_region.shape[1] // 2)
        y_end = min(target_img.shape[0], y_start + mask_region.shape[0])
        x_end = min(target_img.shape[1], x_start + mask_region.shape[1])
        overlay_region = selected_region[:y_end - y_start, :x_end - x_start]
        preview_img_with_overlay[y_start:y_end, x_start:x_end] = overlay_region
        ax.clear()
        ax.imshow(preview_img_with_overlay, cmap='gray')
        plt.title("Click to place the polygon in the destination image")
        plt.draw()
    placement_coords = []
    def on_click(event):
        x_offset, y_offset = int(event.xdata), int(event.ydata)
        placement_coords.append((x_offset, y_offset))
        plt.close()
    def on_motion(event):
        if event.inaxes:
            x_offset, y_offset = int(event.xdata), int(event.ydata)
            update_preview(x_offset, y_offset)
    cid_motion = fig.canvas.mpl_connect('motion_notify_event', on_motion)
    cid_click = fig.canvas.mpl_connect('button_press_event', on_click)
    ax.imshow(preview_img, cmap='gray')
    plt.title("Move mouse to preview and click to place the polygon")
    plt.show()
    if not placement_coords:
        print("No placement position selected. Returning to menu.")
        return
    x_offset, y_offset = placement_coords[0]
    mask_placement = np.zeros_like(target_img)
    y_start = max(0, y_offset - mask_region.shape[0] // 2)
    x_start = max(0, x_offset - mask_region.shape[1] // 2)
    y_end = min(target_img.shape[0], y_start + mask_region.shape[0])
    x_end = min(target_img.shape[1], x_start + mask_region.shape[1])
    mask_placement[y_start:y_end, x_start:x_end] = mask_region[:y_end - y_start, :x_end - x_start]
    source_placement = np.zeros_like(target_img)
    source_placement[y_start:y_end, x_start:x_end] = selected_region[:y_end - y_start, :x_end - x_start]
    cloned_import = seamless_clone(source_placement, target_img, mask_placement, method="import")
    import_path = get_unique_filename(output_dir, "cloned_import", ".png")
    cv2.imwrite(import_path, cloned_import)
    cloned_mix = seamless_clone(source_placement, target_img, mask_placement, method="mix")
    mix_path = get_unique_filename(output_dir, "cloned_mix", ".png")
    cv2.imwrite(mix_path, cloned_mix)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Target Image")
    plt.imshow(target_img, cmap='gray')
    plt.subplot(1, 3, 2)
    plt.title("Seamless Cloning (Importing Gradients)")
    plt.imshow(cloned_import, cmap='gray')
    plt.subplot(1, 3, 3)
    plt.title("Seamless Cloning (Mixing Gradients)")
    plt.imshow(cloned_mix, cmap='gray')
    plt.tight_layout()
    plt.show()
    print(f"Saved cloned images:\n - Importing Gradients: {import_path}\n - Mixing Gradients: {mix_path}")
def task3(output_dir):
    print("Select the source image:")
    source_path = select_file()
    if not source_path:
        print("No source image selected. Returning to menu.")
        return
    print("Select the target image:")
    target_path = select_file()
    if not target_path:
        print("No target image selected. Returning to menu.")
        return
    os.makedirs(output_dir, exist_ok=True)
    source_img_bgr = cv2.imread(source_path)
    target_img_bgr = cv2.imread(target_path)
    if source_img_bgr is None or target_img_bgr is None:
        print("One of the images could not be loaded. Returning to menu.")
        return
    source_img = cv2.cvtColor(source_img_bgr, cv2.COLOR_BGR2RGB)
    target_img = cv2.cvtColor(target_img_bgr, cv2.COLOR_BGR2RGB)
    _, mask = select_region(source_path)
    mask = mask.astype(np.uint8)
    y_indices, x_indices = np.where(mask == 255)
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    selected_region = source_img[y_min:y_max + 1, x_min:x_max + 1]
    mask_region = mask[y_min:y_max + 1, x_min:x_max + 1]
    preview_img = target_img.copy()
    fig, ax = plt.subplots()
    def update_preview(x_offset, y_offset):
        preview_img_with_overlay = target_img.copy()
        y_start = max(0, y_offset - mask_region.shape[0] // 2)
        x_start = max(0, x_offset - mask_region.shape[1] // 2)
        y_end = min(target_img.shape[0], y_start + mask_region.shape[0])
        x_end = min(target_img.shape[1], x_start + mask_region.shape[1])
        overlay_region = selected_region[:y_end - y_start, :x_end - x_start]
        preview_img_with_overlay[y_start:y_end, x_start:x_end] = overlay_region
        ax.clear()
        ax.imshow(preview_img_with_overlay)
        plt.title("Click to place the polygon in the destination image")
        plt.draw()
    placement_coords = []
    def on_click(event):
        x_offset, y_offset = int(event.xdata), int(event.ydata)
        placement_coords.append((x_offset, y_offset))
        plt.close()
    def on_motion(event):
        if event.inaxes:
            x_offset, y_offset = int(event.xdata), int(event.ydata)
            update_preview(x_offset, y_offset)
    cid_motion = fig.canvas.mpl_connect('motion_notify_event', on_motion)
    cid_click = fig.canvas.mpl_connect('button_press_event', on_click)
    ax.imshow(preview_img)
    plt.title("Move mouse to preview and click to place the polygon")
    plt.show()
    if not placement_coords:
        print("No placement position selected. Returning to menu.")
        return
    x_offset, y_offset = placement_coords[0]
    mask_placement = np.zeros_like(target_img[:, :, 0])
    y_start = max(0, y_offset - mask_region.shape[0] // 2)
    x_start = max(0, x_offset - mask_region.shape[1] // 2)
    y_end = min(target_img.shape[0], y_start + mask_region.shape[0])
    x_end = min(target_img.shape[1], x_start + mask_region.shape[1])
    mask_placement[y_start:y_end, x_start:x_end] = mask_region[:y_end - y_start, :x_end - x_start]
    source_placement = np.zeros_like(target_img)
    source_placement[y_start:y_end, x_start:x_end] = selected_region[:y_end - y_start, :x_end - x_start]
    cloned_import = seamless_clone(source_placement, target_img, mask_placement, method="import")
    import_path = get_unique_filename(output_dir, "cloned_import", ".png")
    cv2.imwrite(import_path, cv2.cvtColor(cloned_import, cv2.COLOR_RGB2BGR)) 
    cloned_mix = seamless_clone(source_placement, target_img, mask_placement, method="mix")
    mix_path = get_unique_filename(output_dir, "cloned_mix", ".png")
    cv2.imwrite(mix_path, cv2.cvtColor(cloned_mix, cv2.COLOR_RGB2BGR))
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Target Image")
    plt.imshow(target_img)
    plt.subplot(1, 3, 2)
    plt.title("Seamless Cloning (Importing Gradients)")
    plt.imshow(cloned_import)
    plt.subplot(1, 3, 3)
    plt.title("Seamless Cloning (Mixing Gradients)")
    plt.imshow(cloned_mix)
    plt.tight_layout()
    plt.show()
    print(f"Saved cloned images:\n - Importing Gradients: {import_path}\n - Mixing Gradients: {mix_path}")
def task4(output_dir):
    """
    Task 4: Texture flattening for colored images.
    """
    print("Select the image for texture flattening:")
    image_path = select_file()
    if not image_path:
        print("No image selected. Returning to menu.")
        return
    img = cv2.imread(image_path)
    if img is None:
        print("Failed to load the image. Returning to menu.")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = np.ones(img_rgb.shape[:2], dtype=np.uint8) * 255
    flattened_img = texture_flattening(img_rgb, mask)
    flattened_path = get_unique_filename(output_dir, "texture_flattened", ".png")
    cv2.imwrite(flattened_path, cv2.cvtColor(flattened_img, cv2.COLOR_RGB2BGR))
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(img_rgb)
    plt.subplot(1, 3, 2)
    plt.title("Edge Mask")
    plt.imshow(edge_detection(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), method="canny"), cmap="gray")
    plt.subplot(1, 3, 3)
    plt.title("Flattened Image")
    plt.imshow(flattened_img)
    plt.tight_layout()
    plt.show()
    print(f"Texture flattened color image saved at: {flattened_path}")
def main_menu():
    while True:
        print("\nSelect a Task:")
        print("1. Task 1 - Region Filling")
        print("2. Task 2 - Seamless Cloning")
        print("3. Task 3 - Seamless Cloning for Color Images")
        print("4. Task 4 - Texture Flattening")
        print("5. Exit")
        choice = input("Enter your choice (1-5): ").strip()
        if choice == "1":
            output_dir = "Results/Task1"
            task1(output_dir)
        elif choice == "2":
            output_dir = "Results/Task2"
            task2(output_dir)
        elif choice == "3":
            output_dir = "Results/Task3"
            task3(output_dir)
        elif choice == "4":
            output_dir = "Results/Task4"
            task4(output_dir)
        elif choice == "5":
            print("Exiting program. Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main_menu()
